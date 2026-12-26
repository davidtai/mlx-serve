//! Completeness contract tests for tool-call parsing (#1796 + #1742):
//! - Comptime invariant: `ParsedToolCall.read` (5-state `ReadStatus`) and `span` have NO defaults.
//! - Cut at every byte (including inside tool names) for all 12 formats: under a cut, any executable
//!   call must have the exact full name and arguments; Mistral/Harmony become `.whole` at the final `}`.
//! - `.open` vs `.cut` vs `.whole` for tag-with-parameters formats (empty unclosed = `.cut`, complete
//!   params with no close tag and clean tail = `.open`, partial trailing tag = `.cut`).
//! - Final safety net is state-monotonic (never upgrades `.cut` to `.repaired`/`.whole`).
//! - Inferred/bare-JSON calls and post-`<think>` calls carry exact `text`-relative `span`.
//! - Over-deep nesting is `.unreadable` in EVERY format; `"[0m"` x 130 plain text stays `.whole`.
//! - Closing markers inside quoted strings never truncate values or hijack tool names.
//! - Mixed whole + cut / whole + unreadable calls preserve good calls and exact `span` order.

const std = @import("std");
const testing = std.testing;

const parse = @import("parse.zig");
const json_infer = @import("json_infer.zig");
const json_text = @import("../../../sdk/util/json_text.zig");
const parseToolCalls = parse.parseToolCalls;
const ParsedToolCall = parse.ParsedToolCall;
const ReadStatus = parse.ReadStatus;

fn freeCalls(allocator: std.mem.Allocator, calls: []ParsedToolCall) void {
    for (calls) |tc| {
        allocator.free(tc.name);
        allocator.free(tc.arguments);
    }
    allocator.free(calls);
}

/// Under a cut (stop string / max_tokens), ONLY `.whole` and `.repaired` may execute.
/// `.open` requires natural EOS (decided by the post-parser owner).
fn isExecUnderCut(tc: ParsedToolCall) bool {
    return tc.read == .whole or tc.read == .repaired;
}

fn expectExactEditCall(allocator: std.mem.Allocator, tc: ParsedToolCall) !void {
    try testing.expectEqualStrings("edit_file", tc.name);
    var parsed = try json_text.parseFromSlice(std.json.Value, allocator, tc.arguments, .{});
    defer parsed.deinit();
    try testing.expect(parsed.value == .object);
    const obj = parsed.value.object;
    const path_v = obj.get("path") orelse return error.MissingPath;
    try testing.expect(path_v == .string);
    try testing.expectEqualStrings("a.zig", path_v.string);
    const line_v = obj.get("line") orelse return error.MissingLine;
    switch (line_v) {
        .integer => |n| try testing.expectEqual(@as(i64, 7), n),
        .string => |s| try testing.expectEqualStrings("7", s),
        else => return error.BadLineType,
    }
}

fn checkValidSpan(text: []const u8, tc: ParsedToolCall) !void {
    try testing.expect(tc.span.start <= tc.span.end);
    try testing.expect(tc.span.end <= text.len);
}

fn checkCutAtEveryByte(allocator: std.mem.Allocator, label: []const u8, full: []const u8) !void {
    // Full text must produce exactly 1 executable call with exact args and valid span.
    {
        const calls = (try parseToolCalls(allocator, full)) orelse {
            std.debug.print("FAIL [{s}] full text returned null\n", .{label});
            return error.FullTextReturnedNull;
        };
        defer freeCalls(allocator, calls);
        var exec_count: usize = 0;
        for (calls) |tc| {
            try checkValidSpan(full, tc);
            if (!isExecUnderCut(tc)) continue;
            exec_count += 1;
            try expectExactEditCall(allocator, tc);
        }
        if (exec_count != 1) {
            std.debug.print("FAIL [{s}] full text exec_count={d}\n", .{ label, exec_count });
            return error.ExpectedOneExecutableCall;
        }
    }

    // Every byte prefix (including cuts inside tool names) must yield EITHER zero
    // executable calls OR the exact full call.
    for (0..full.len) |cut_at| {
        const prefix = full[0..cut_at];
        const calls = (try parseToolCalls(allocator, prefix)) orelse continue;
        defer freeCalls(allocator, calls);
        var exec_count: usize = 0;
        for (calls) |tc| {
            try checkValidSpan(prefix, tc);
            if (!isExecUnderCut(tc)) continue;
            exec_count += 1;
            expectExactEditCall(allocator, tc) catch |err| {
                std.debug.print("FAIL [{s}] cut@{d}/{d} yielded partial/invented call read={s} name={s} args={s} ({s})\n", .{
                    label, cut_at, full.len, @tagName(tc.read), tc.name, tc.arguments, @errorName(err),
                });
                return err;
            };
        }
        if (exec_count > 1) {
            std.debug.print("FAIL [{s}] cut@{d}/{d} yielded {d} executable calls\n", .{ label, cut_at, full.len, exec_count });
            return error.TooManyCalls;
        }
    }
}

test "completeness: cut at every byte across all 12 tool formats" {
    const allocator = testing.allocator;
    const formats = [_]struct { label: []const u8, full: []const u8 }{
        .{
            .label = "hermes-json",
            .full = "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"line\":7}}</tool_call>",
        },
        .{
            .label = "qwen-xml",
            .full = "<tool_call>\n<function=edit_file>\n<parameter=path>\na.zig\n</parameter>\n<parameter=line>\n7\n</parameter>\n</function>\n</tool_call>",
        },
        .{
            .label = "mistral",
            .full = "[TOOL_CALLS]edit_file[ARGS]{\"path\":\"a.zig\",\"line\":7}",
        },
        .{
            .label = "inkling",
            .full = "<|message_model|>edit_file<|content_invoke_tool_json|>{\"name\":\"edit_file\",\"args\":{\"path\":\"a.zig\",\"line\":7}}<|end_message|>",
        },
        .{
            .label = "harmony",
            .full = "<|channel|>commentary to=functions.edit_file<|message|>{\"path\":\"a.zig\",\"line\":7}<|call|>",
        },
        .{
            .label = "muse-atem",
            .full = "<|start|>assistant to=edit_file<|message|><atem:function_calls><atem:invoke name=\"edit_file\"><atem:parameter name=\"path\">a.zig</atem:parameter><atem:parameter name=\"line\">7</atem:parameter></atem:invoke></atem:function_calls><|eot|>",
        },
        .{
            .label = "ctrl-tags",
            .full = "<ctrl3>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"line\":7}}<ctrl4>",
        },
        .{
            .label = "gemma4",
            .full = "<|tool_call>call:edit_file{path:<|\"|>a.zig<|\"|>,line:7}<tool_call|>",
        },
        .{
            .label = "dsml",
            .full = "<｜DSML｜function_calls><｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\" string=\"true\">a.zig</｜DSML｜parameter><｜DSML｜parameter name=\"line\" string=\"false\">7</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>",
        },
        .{
            .label = "minicpm5",
            .full = "<function name=\"edit_file\"><param name=\"path\">a.zig</param><param name=\"line\">7</param></function>",
        },
        .{
            .label = "hy3",
            .full = "<tool_call:sfx>edit_file<tool_sep:sfx><arg_key:sfx>path</arg_key:sfx><arg_value:sfx>a.zig</arg_value:sfx><arg_key:sfx>line</arg_key:sfx><arg_value:sfx>7</arg_value:sfx></tool_call:sfx>",
        },
        .{
            .label = "pythonic",
            .full = "<|tool_call_start|>[edit_file(path='a.zig', line=7)]<|tool_call_end|>",
        },
    };

    var failed_formats: usize = 0;
    for (formats) |fmt| {
        checkCutAtEveryByte(allocator, fmt.label, fmt.full) catch {
            failed_formats += 1;
        };
    }
    try testing.expectEqual(@as(usize, 0), failed_formats);

    // Mistral and Harmony become `.whole` precisely from the closing `}` of arguments on.
    const mistral_full = "[TOOL_CALLS]edit_file[ARGS]{\"path\":\"a.zig\",\"line\":7}";
    const mistral_brace = std.mem.lastIndexOfScalar(u8, mistral_full, '}').?;
    {
        const before = try parseToolCalls(allocator, mistral_full[0..mistral_brace]);
        defer if (before) |c| freeCalls(allocator, c);
        if (before) |c| {
            for (c) |tc| try testing.expect(!isExecUnderCut(tc));
        }
        const at = (try parseToolCalls(allocator, mistral_full[0 .. mistral_brace + 1])) orelse return error.ExpectedWhole;
        defer freeCalls(allocator, at);
        try testing.expectEqual(ReadStatus.whole, at[0].read);
    }
    const harmony_full = "<|channel|>commentary to=functions.edit_file<|message|>{\"path\":\"a.zig\",\"line\":7}<|call|>";
    const harmony_brace = std.mem.lastIndexOfScalar(u8, harmony_full, '}').?;
    {
        const before = try parseToolCalls(allocator, harmony_full[0..harmony_brace]);
        defer if (before) |c| freeCalls(allocator, c);
        if (before) |c| {
            for (c) |tc| try testing.expect(!isExecUnderCut(tc));
        }
        const at = (try parseToolCalls(allocator, harmony_full[0 .. harmony_brace + 1])) orelse return error.ExpectedWhole;
        defer freeCalls(allocator, at);
        try testing.expectEqual(ReadStatus.whole, at[0].read);
    }
}

test "completeness: open vs cut for tag-with-parameters formats" {
    const allocator = testing.allocator;

    // 1. Empty arguments without closing tag -> NEVER `.open` or `.whole` (must be `.cut` or null).
    const empty_unclosed = [_][]const u8{
        "<tool_call><function=get_time>",
        "<atem:invoke name=\"get_time\">",
        "<｜DSML｜invoke name=\"get_time\">",
        "<function name=\"get_time\"><param name=\"x\">",
        "<tool_call:sfx>get_time<tool_sep:sfx>",
    };
    for (empty_unclosed) |text| {
        const calls = (try parseToolCalls(allocator, text)) orelse continue;
        defer freeCalls(allocator, calls);
        for (calls) |tc| {
            try testing.expectEqual(ReadStatus.cut, tc.read);
        }
    }

    // 2. Complete parameter(s) without closing tag and clean tail -> `.open`.
    const open_cases = [_][]const u8{
        "<tool_call>\n<function=edit_file>\n<parameter=path>a.zig</parameter>\n",
        "<atem:invoke name=\"edit_file\"><atem:parameter name=\"path\">a.zig</atem:parameter>  ",
        "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\" string=\"true\">a.zig</｜DSML｜parameter>\n",
        "<function name=\"edit_file\"><param name=\"path\">a.zig</param>",
        "<tool_call:sfx>edit_file<tool_sep:sfx><arg_key:sfx>path</arg_key:sfx><arg_value:sfx>a.zig</arg_value:sfx>",
    };
    for (open_cases) |text| {
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedOpenCall;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqual(ReadStatus.open, calls[0].read);
    }

    // 3. Complete parameter followed by partial next tag / partial close tag -> `.cut` (not `.open`).
    const partial_tail_cases = [_][]const u8{
        "<tool_call><function=edit_file><parameter=path>a.zig</parameter><para",
        "<tool_call><function=edit_file><parameter=path>a.zig</parameter></func",
        "<atem:invoke name=\"edit_file\"><atem:parameter name=\"path\">a.zig</atem:parameter><atem:para",
        "<atem:invoke name=\"edit_file\"><atem:parameter name=\"path\">a.zig</atem:parameter></atem:inv",
        "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\" string=\"true\">a.zig</｜DSML｜parameter><｜DSML｜par",
        "<function name=\"edit_file\"><param name=\"path\">a.zig</param></func",
        "<tool_call:sfx>edit_file<tool_sep:sfx><arg_key:sfx>path</arg_key:sfx><arg_value:sfx>a.zig</arg_value:sfx></tool_call:sf",
    };
    for (partial_tail_cases) |text| {
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedCutCall;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqual(ReadStatus.cut, calls[0].read);
    }
}

test "completeness: over-deep nesting is unreadable in every format; [0m x 130 stays whole" {
    const allocator = testing.allocator;
    const open130: [130]u8 = @splat('[');
    const close130: [130]u8 = @splat(']');
    const deep_arr = open130 ++ "1" ++ close130;

    const over_deep_cases = [_]struct { label: []const u8, text: []const u8 }{
        .{ .label = "hermes-json-closed", .text = "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"edits\":" ++ deep_arr ++ "}}</tool_call>" },
        .{ .label = "hermes-json-unclosed", .text = "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"edits\":" ++ open130 },
        .{ .label = "qwen-xml-param", .text = "<tool_call><function=edit_file><parameter=edits>" ++ deep_arr ++ "</parameter></function></tool_call>" },
        .{ .label = "mistral-closed", .text = "[TOOL_CALLS]edit_file[ARGS]{\"edits\":" ++ deep_arr ++ "}" },
        .{ .label = "mistral-unclosed", .text = "[TOOL_CALLS]edit_file[ARGS]{\"edits\":" ++ open130 },
        .{ .label = "inkling-raw", .text = "<|message_model|>edit_file<|content_invoke_tool_json|>{\"name\":\"edit_file\",\"args\":{\"edits\":" ++ deep_arr ++ "}}<|end_message|>" },
        .{ .label = "harmony-closed", .text = "<|channel|>commentary to=functions.edit_file<|message|>{\"edits\":" ++ deep_arr ++ "}<|call|>" },
        .{ .label = "harmony-unclosed", .text = "<|channel|>commentary to=functions.edit_file<|message|>{\"edits\":" ++ open130 },
        .{ .label = "atem-closed", .text = "<atem:invoke name=\"edit_file\"><atem:parameter name=\"edits\">" ++ deep_arr ++ "</atem:parameter></atem:invoke>" },
        .{ .label = "atem-unclosed", .text = "<|start|>assistant to=edit_file<|message|><atem:function_calls><atem:invoke name=\"edit_file\"><atem:parameter name=\"edits\">" ++ open130 },
        .{ .label = "ctrl-closed", .text = "<ctrl3>{\"name\":\"edit_file\",\"arguments\":{\"edits\":" ++ deep_arr ++ "}}<ctrl4>" },
        .{ .label = "ctrl-unclosed", .text = "<ctrl3>{\"name\":\"edit_file\",\"arguments\":{\"edits\":" ++ open130 },
        .{ .label = "gemma4-json", .text = "<|tool_call>call:edit_file{\"edits\":" ++ deep_arr ++ "}<tool_call|>" },
        .{ .label = "gemma4-custom", .text = "<|tool_call>call:edit_file{edits:" ++ deep_arr ++ "}<tool_call|>" },
        .{ .label = "gemma4-custom-str", .text = "<|tool_call>call:edit_file{edits:<|\"|>" ++ deep_arr ++ "<|\"|>}<tool_call|>" },
        .{ .label = "dsml-param", .text = "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"edits\" string=\"false\">" ++ deep_arr ++ "</｜DSML｜parameter></｜DSML｜invoke>" },
        .{ .label = "minicpm5-param", .text = "<function name=\"edit_file\"><param name=\"edits\">" ++ deep_arr ++ "</param></function>" },
        .{ .label = "hy3-param", .text = "<tool_call:sfx>edit_file<tool_sep:sfx><arg_key:sfx>edits</arg_key:sfx><arg_value:sfx>" ++ deep_arr ++ "</arg_value:sfx></tool_call:sfx>" },
        .{ .label = "pythonic-list", .text = "<|tool_call_start|>[edit_file(edits=" ++ deep_arr ++ ")]<|tool_call_end|>" },
        .{ .label = "pythonic-str", .text = "<|tool_call_start|>[edit_file(edits='" ++ deep_arr ++ "')]<|tool_call_end|>" },
    };
    for (over_deep_cases) |c| {
        const calls = (try parseToolCalls(allocator, c.text)) orelse {
            std.debug.print("FAIL [{s}] expected unreadable/cut proposal, got null\n", .{c.label});
            return error.ExpectedProposal;
        };
        defer freeCalls(allocator, calls);
        for (calls) |tc| {
            try checkValidSpan(c.text, tc);
            if (tc.read != .unreadable and tc.read != .cut) {
                std.debug.print("FAIL [{s}] over-deep got read={s}\n", .{ c.label, @tagName(tc.read) });
                return error.OverDeepBecameExecutable;
            }
        }
    }

    // Plain ANSI text `"[0m"` repeated 130 times inside a string argument stays `.whole`.
    var ansi = std.ArrayList(u8).empty;
    defer ansi.deinit(allocator);
    for (0..130) |_| try ansi.appendSlice(allocator, "[0m");

    const ansi_cases = [_][]const u8{
        try std.fmt.allocPrint(allocator, "<tool_call>{{\"name\":\"log\",\"arguments\":{{\"text\":\"{s}\"}}}}</tool_call>", .{ansi.items}),
        try std.fmt.allocPrint(allocator, "<tool_call><function=log><parameter=text>{s}</parameter></function></tool_call>", .{ansi.items}),
        try std.fmt.allocPrint(allocator, "<atem:invoke name=\"log\"><atem:parameter name=\"text\">{s}</atem:parameter></atem:invoke>", .{ansi.items}),
        try std.fmt.allocPrint(allocator, "[TOOL_CALLS]log[ARGS]{{\"text\":\"{s}\"}}", .{ansi.items}),
        try std.fmt.allocPrint(allocator, "<|message_model|>log<|content_invoke_tool_json|>{{\"name\":\"log\",\"args\":{{\"text\":\"{s}\"}}}}<|end_message|>", .{ansi.items}),
    };
    defer for (ansi_cases) |s| allocator.free(s);
    for (ansi_cases) |text| {
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedAnsiWhole;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqual(ReadStatus.whole, calls[0].read);
        var p = try json_text.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer p.deinit();
        try testing.expectEqualStrings(ansi.items, p.value.object.get("text").?.string);
    }
}

test "completeness: unclosed 300-bracket parameter in Qwen XML, MiniCPM5, Hy3, and DSML is never open or executable" {
    const allocator = testing.allocator;
    const open300: [300]u8 = @splat('[');

    const cases = [_]struct { label: []const u8, text: []const u8 }{
        // Bare unclosed 300-bracket parameter (zero completed params).
        .{ .label = "qwen-xml-unclosed-300", .text = "<tool_call>\n<function=edit_file>\n<parameter=edits>" ++ open300 },
        .{ .label = "qwen-xml-unclosed-300-with-close-tag", .text = "<tool_call>\n<function=edit_file>\n<parameter=edits>" ++ open300 ++ "</tool_call>" },
        .{ .label = "minicpm5-unclosed-300", .text = "<function name=\"edit_file\"><param name=\"edits\">" ++ open300 },
        .{ .label = "hy3-unclosed-300", .text = "<tool_call:opensource>edit_file<tool_sep:opensource><arg_key:opensource>edits</arg_key:opensource><arg_value:opensource>" ++ open300 },
        .{ .label = "dsml-unclosed-300", .text = "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"edits\" string=\"false\">" ++ open300 },
        // One complete parameter before the unclosed 300-bracket parameter: MUST NOT be `.open`.
        .{ .label = "qwen-xml-complete-then-unclosed-300", .text = "<tool_call>\n<function=edit_file>\n<parameter=path>a.zig</parameter>\n<parameter=edits>" ++ open300 },
        .{ .label = "qwen-xml-complete-then-unclosed-300-with-close-tag", .text = "<tool_call>\n<function=edit_file>\n<parameter=path>a.zig</parameter>\n<parameter=edits>" ++ open300 ++ "</tool_call>" },
        .{ .label = "minicpm5-complete-then-unclosed-300", .text = "<function name=\"edit_file\"><param name=\"path\">a.zig</param><param name=\"edits\">" ++ open300 },
        .{ .label = "hy3-complete-then-unclosed-300", .text = "<tool_call:opensource>edit_file<tool_sep:opensource><arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.zig</arg_value:opensource><arg_key:opensource>edits</arg_key:opensource><arg_value:opensource>" ++ open300 },
        .{ .label = "dsml-complete-then-unclosed-300", .text = "<｜DSML｜invoke name=\"edit_file\"><｜DSML｜parameter name=\"path\" string=\"true\">a.zig</｜DSML｜parameter><｜DSML｜parameter name=\"edits\" string=\"false\">" ++ open300 },
    };

    for (cases) |c| {
        const calls = (try parseToolCalls(allocator, c.text)) orelse continue;
        defer freeCalls(allocator, calls);
        for (calls) |tc| {
            try checkValidSpan(c.text, tc);
            if (tc.read != .cut and tc.read != .unreadable) {
                std.debug.print("FAIL [{s}] got read={s} name={s} args={s}\n", .{
                    c.label, @tagName(tc.read), tc.name, tc.arguments,
                });
                return error.UnclosedDeepParamNotCutOrUnreadable;
            }
        }
    }
}

test "completeness: marker inside quoted string never truncates value or hijacks name" {
    const allocator = testing.allocator;
    {
        const text = "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"content\":\"<function=evil><parameter=x>1</parameter></function>\"}}</tool_call>";
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedCall;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqual(ReadStatus.whole, calls[0].read);
        try testing.expectEqualStrings("edit_file", calls[0].name);
    }
    {
        const text = "<|tool_call>call:edit_file{content:<|\"|>before <tool_call|> after<|\"|>}<tool_call|>";
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedCall;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqual(ReadStatus.whole, calls[0].read);
        try testing.expectEqualStrings("edit_file", calls[0].name);
        var p = try json_text.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer p.deinit();
        try testing.expectEqualStrings("before <tool_call|> after", p.value.object.get("content").?.string);
    }
    {
        const text = "<|tool_call_start|>[edit_file(content='before <|tool_call_end|> after')]<|tool_call_end|>";
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedCall;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqual(ReadStatus.whole, calls[0].read);
        try testing.expectEqualStrings("edit_file", calls[0].name);
        var p = try json_text.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer p.deinit();
        try testing.expectEqualStrings("before <|tool_call_end|> after", p.value.object.get("content").?.string);
    }
}

test "completeness: mixed order and post-think spans are exact in text coordinates" {
    const allocator = testing.allocator;
    // 1. Leading `<think>` + whole call + cut call: spans index into full `text`.
    {
        const prefix = "<think>planning</think>\n";
        const c1 = "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"line\":7}}</tool_call>";
        const mid = " between ";
        const c2 = "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"par";
        const text = prefix ++ c1 ++ mid ++ c2;
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedCall;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 2), calls.len);
        try testing.expectEqual(ReadStatus.whole, calls[0].read);
        try testing.expectEqualStrings(c1, text[calls[0].span.start..calls[0].span.end]);
        try testing.expectEqual(ReadStatus.cut, calls[1].read);
        try testing.expectEqualStrings(c2, text[calls[1].span.start..calls[1].span.end]);
    }
    // 2. Unreadable over-deep call followed by whole call preserves both spans in order.
    {
        const open130: [130]u8 = @splat('[');
        const close130: [130]u8 = @splat(']');
        const c1 = "<tool_call>{\"name\":\"bad\",\"arguments\":{\"x\":" ++ open130 ++ close130 ++ "}}</tool_call>";
        const c2 = "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"line\":7}}</tool_call>";
        const text = "pre " ++ c1 ++ " mid " ++ c2 ++ " post";
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedCalls;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 2), calls.len);
        try testing.expectEqual(ReadStatus.unreadable, calls[0].read);
        try testing.expectEqualStrings(c1, text[calls[0].span.start..calls[0].span.end]);
        try testing.expectEqual(ReadStatus.whole, calls[1].read);
        try testing.expectEqualStrings(c2, text[calls[1].span.start..calls[1].span.end]);
    }
    // 3. Inferred bare-JSON calls carry `read` and exact `text`-relative `span`.
    {
        const obj = "{\"path\":\"a.zig\",\"line\":7}";
        const tools =
            \\[{"type":"function","function":{"name":"edit_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer"}},"required":["path","line"]}}}]
        ;
        const fenced = "```json\n" ++ obj ++ "\n```";
        const calls_c = (try json_infer.inferBareJsonToolCallsFromContent(allocator, fenced, tools)) orelse return error.ExpectedInferred;
        defer freeCalls(allocator, calls_c);
        try testing.expectEqual(@as(usize, 1), calls_c.len);
        try testing.expectEqual(ReadStatus.whole, calls_c[0].read);
        try testing.expectEqualStrings(obj, fenced[calls_c[0].span.start..calls_c[0].span.end]);

        const with_think = "<think>plan</think>\n" ++ obj;
        const calls_t = (try json_infer.inferBareJsonToolCalls(allocator, with_think, tools)) orelse return error.ExpectedInferred;
        defer freeCalls(allocator, calls_t);
        try testing.expectEqual(@as(usize, 1), calls_t.len);
        try testing.expectEqual(ReadStatus.whole, calls_t[0].read);
        try testing.expectEqualStrings(obj, with_think[calls_t[0].span.start..calls_t[0].span.end]);

        const bare_named = "{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"line\":7}}";
        const with_prose = "<think>ok</think>\nHere: " ++ bare_named ++ " end";
        const calls_b = (try parseToolCalls(allocator, with_prose)) orelse return error.ExpectedBareNamed;
        defer freeCalls(allocator, calls_b);
        try testing.expectEqual(@as(usize, 1), calls_b.len);
        try testing.expectEqual(ReadStatus.whole, calls_b[0].read);
        try testing.expect(calls_b[0].inferred);
        try testing.expectEqualStrings(bare_named, with_prose[calls_b[0].span.start..calls_b[0].span.end]);
    }
}

test "completeness: explicit zero-arg calls and missing-closing-tag complete calls stay whole" {
    const allocator = testing.allocator;
    const zero_arg_cases = [_][]const u8{
        "<tool_call>{\"name\":\"get_time\",\"arguments\":{}}</tool_call>",
        "<tool_call><function=get_time></function></tool_call>",
        "[TOOL_CALLS]get_time[ARGS]{}",
        "<|message_model|>get_time<|content_invoke_tool_json|>{\"name\":\"get_time\",\"args\":{}}<|end_message|>",
        "<|channel|>commentary to=functions.get_time<|message|>{}<|call|>",
        "<|start|>assistant to=get_time<|message|><atem:function_calls><atem:invoke name=\"get_time\"></atem:invoke></atem:function_calls><|eot|>",
        "<ctrl3>{\"name\":\"get_time\",\"arguments\":{}}<ctrl4>",
        "<|tool_call>call:get_time{}<tool_call|>",
        "<｜DSML｜invoke name=\"get_time\"></｜DSML｜invoke>",
        "<function name=\"get_time\"></function>",
        "<tool_call:sfx>get_time</tool_call:sfx>",
        "<|tool_call_start|>[get_time()]<|tool_call_end|>",
    };
    for (zero_arg_cases) |text| {
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedZeroArgCall;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqual(ReadStatus.whole, calls[0].read);
        try testing.expectEqualStrings("get_time", calls[0].name);
        try testing.expectEqualStrings("{}", calls[0].arguments);
    }

    const no_close_tag_complete = [_][]const u8{
        "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"line\":7}}",
        "<tool_call><function=edit_file><parameter=path>a.zig</parameter><parameter=line>7</parameter></function>",
        "[TOOL_CALLS]edit_file[ARGS]{\"path\":\"a.zig\",\"line\":7}",
        "<|message_model|>edit_file<|content_invoke_tool_json|>{\"name\":\"edit_file\",\"args\":{\"path\":\"a.zig\",\"line\":7}}",
        "<|channel|>commentary to=functions.edit_file<|message|>{\"path\":\"a.zig\",\"line\":7}",
        "<ctrl3>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"line\":7}}",
        "<|tool_call>call:edit_file{path:<|\"|>a.zig<|\"|>,line:7}",
        "<|tool_call_start|>[edit_file(path='a.zig', line=7)]",
    };
    for (no_close_tag_complete) |text| {
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedCompleteCall;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqual(ReadStatus.whole, calls[0].read);
        try expectExactEditCall(allocator, calls[0]);
    }
}

test "completeness: repaired vs cut vs unreadable, monotonicity, and no-default comptime invariant" {
    const allocator = testing.allocator;

    // Comptime invariant: BOTH `read` and `span` exist on `ParsedToolCall` and have NO default value.
    comptime {
        const s = @typeInfo(ParsedToolCall).@"struct";
        var found_read = false;
        var found_span = false;
        for (s.field_names, 0..) |fname, fi| {
            if (std.mem.eql(u8, fname, "read")) {
                found_read = true;
                if (s.field_attrs[fi].default_value_ptr != null) {
                    @compileError("ParsedToolCall.read must not have a default value");
                }
            }
            if (std.mem.eql(u8, fname, "span")) {
                found_span = true;
                if (s.field_attrs[fi].default_value_ptr != null) {
                    @compileError("ParsedToolCall.span must not have a default value");
                }
            }
        }
        if (!found_read) @compileError("ParsedToolCall.read field missing");
        if (!found_span) @compileError("ParsedToolCall.span field missing");
    }

    // 1. Repaired: unescaped newline inside a complete string argument -> `.repaired`.
    {
        const text = "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"content\":\"line1\nline2\"}}</tool_call>";
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedRepairedCall;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqual(ReadStatus.repaired, calls[0].read);
    }

    // 2. Missing closing brace WITH closing tag -> `.repaired`; WITHOUT closing tag -> `.cut`.
    {
        const closed = "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\"</tool_call>";
        const calls_c = (try parseToolCalls(allocator, closed)) orelse return error.ExpectedClosedRepair;
        defer freeCalls(allocator, calls_c);
        try testing.expectEqual(@as(usize, 1), calls_c.len);
        try testing.expectEqual(ReadStatus.repaired, calls_c[0].read);

        const unclosed = "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\"";
        const calls_u = (try parseToolCalls(allocator, unclosed)) orelse return error.ExpectedCutCall;
        defer freeCalls(allocator, calls_u);
        try testing.expectEqual(@as(usize, 1), calls_u.len);
        try testing.expectEqual(ReadStatus.cut, calls_u[0].read);
    }

    // 3. State monotonicity: a cut Gemma 4 call with a bad escape in an earlier completed
    //    parameter triggers the safety net's loose-repair, yet MUST remain `.cut` (never `.repaired`).
    {
        const text = "<|tool_call>call:edit_file{path:\"a\\q.zig\",content:<|\"|>half";
        const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedCutCall;
        defer freeCalls(allocator, calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqual(ReadStatus.cut, calls[0].read);
    }

    // 4. Unreadable: balanced non-JSON body in Harmony -> `.unreadable`.
    {
        const harm_bad = "<|channel|>commentary to=functions.edit_file<|message|>{not valid json}<|call|>";
        const calls_h = (try parseToolCalls(allocator, harm_bad)) orelse return error.ExpectedUnreadableCall;
        defer freeCalls(allocator, calls_h);
        try testing.expectEqual(@as(usize, 1), calls_h.len);
        try testing.expectEqual(ReadStatus.unreadable, calls_h[0].read);
    }
}

test "completeness: bare JSON array past depth limit or mixed/truncated never falls back to first item" {
    const allocator = testing.allocator;
    // Item 1 alone has depth 128 (`{` + `{"x":` + 126 `[`), so inside an outer `[...]`
    // the array has depth 129 (> 128). Must NOT fall back to the first `{` and drop sibling 2.
    const open126: [126]u8 = @splat('[');
    const close126: [126]u8 = @splat(']');
    const item1 = "{\"name\":\"edit_file\",\"arguments\":{\"x\":" ++ open126 ++ "1" ++ close126 ++ "}}";
    const item2 = "{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.zig\"}}";
    const raw_arr = "[" ++ item1 ++ "," ++ item2 ++ "]";
    const fenced_arr = "```json\n" ++ raw_arr ++ "\n```";

    for ([_][]const u8{ raw_arr, fenced_arr }) |text| {
        const calls = (try parseToolCalls(allocator, text)) orelse continue;
        defer freeCalls(allocator, calls);
        for (calls) |tc| {
            try checkValidSpan(text, tc);
            if (tc.read != .unreadable) {
                std.debug.print("FAIL over-deep bare array yielded read={s} name={s}\n", .{ @tagName(tc.read), tc.name });
                return error.OverDeepArrayFellBackToFirstItem;
            }
        }
    }

    // Mixed array (valid call + prose element): all-or-nothing, must NOT fall back to item 1.
    const mixed_arr = "[{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"line\":7}}, \"prose\"]";
    try testing.expect((try parseToolCalls(allocator, mixed_arr)) == null);

    // Gemma 4 custom format boundary matches unified MAX_JSON_NESTING_DEPTH:
    // 127 nested arrays inside the root `{...}` (total depth 128) is `.whole`; 128 (total 129) is `.unreadable`.
    {
        const open127: [127]u8 = @splat('[');
        const close127: [127]u8 = @splat(']');
        const ok128 = "<|tool_call>call:edit_file{edits:" ++ open127 ++ "1" ++ close127 ++ "}<tool_call|>";
        const calls_ok = (try parseToolCalls(allocator, ok128)) orelse return error.ExpectedGemma128Whole;
        defer freeCalls(allocator, calls_ok);
        try testing.expectEqual(@as(usize, 1), calls_ok.len);
        try testing.expectEqual(ReadStatus.whole, calls_ok[0].read);

        const open128: [128]u8 = @splat('[');
        const close128: [128]u8 = @splat(']');
        const bad129 = "<|tool_call>call:edit_file{edits:" ++ open128 ++ "1" ++ close128 ++ "}<tool_call|>";
        const calls_bad = (try parseToolCalls(allocator, bad129)) orelse return error.ExpectedGemma129Unreadable;
        defer freeCalls(allocator, calls_bad);
        try testing.expectEqual(@as(usize, 1), calls_bad.len);
        try testing.expectEqual(ReadStatus.unreadable, calls_bad[0].read);
    }

    // Truncated array (complete item 1 + cut item 2): must NOT execute item 1 while dropping item 2.
    const trunc_arr = "[{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.zig\",\"line\":7}}, {\"name\":\"read_file\",\"arguments\":{\"path\":\"cut";
    if (try parseToolCalls(allocator, trunc_arr)) |calls| {
        defer freeCalls(allocator, calls);
        for (calls) |tc| {
            try checkValidSpan(trunc_arr, tc);
            try testing.expect(tc.read == .cut or tc.read == .unreadable);
        }
    }
}
