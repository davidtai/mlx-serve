//! Control-tag tool-call parser (`<ctrl3>{"name":...,"arguments":...}<ctrl4>`).

const std = @import("std");
const testing = std.testing;

const CTRL_TOOL_OPEN = @import("../reasoning/think_tags.zig").CTRL_TOOL_OPEN;
const CTRL_TOOL_CLOSE = @import("../reasoning/think_tags.zig").CTRL_TOOL_CLOSE;
const ParsedToolCall = @import("parse.zig").ParsedToolCall;
const ReadStatus = @import("parse.zig").ReadStatus;
const parseToolCalls = @import("parse.zig").parseToolCalls;
const balancedJsonObject = @import("json_infer.zig").balancedJsonObject;
const truncatedJsonCallNameUnchecked = @import("json_infer.zig").truncatedJsonCallNameUnchecked;
const tryParseJsonToolCall = @import("json_repair.zig").tryParseJsonToolCall;
const tryParseJsonToolCallWithMode = @import("json_repair.zig").tryParseJsonToolCallWithMode;
const unwrapDoubleBraces = @import("json_repair.zig").unwrapDoubleBraces;
const freeParsedCalls = @import("dsml.zig").freeParsedCalls;
const call_end = @import("call_end.zig");
const json_text = @import("../../../sdk/util/json_text.zig");

/// Parse `<ctrl3>{"name":"...","arguments":{...}}<ctrl4>` tool calls from `text`.
/// Uses string-aware brace balancing before searching for `<ctrl4>`, so literal
/// `<ctrl3>` / `<ctrl4>` text inside a JSON string argument never truncates a call.
pub fn parseCtrlToolCalls(allocator: std.mem.Allocator, text: []const u8, calls: *std.ArrayList(ParsedToolCall)) !void {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, CTRL_TOOL_OPEN)) |open_pos| {
        const body_start = open_pos + CTRL_TOOL_OPEN.len;
        const after = std.mem.trimStart(u8, text[body_start..], " \t\n\r");
        const after_off = text.len - after.len;

        if (std.mem.startsWith(u8, after, "{")) {
            if (balancedJsonObject(after)) |obj| {
                const candidate = unwrapDoubleBraces(obj);
                if (tryParseJsonToolCallWithMode(allocator, candidate, false)) |tc_in| {
                    var tc = tc_in;
                    var next_pos = after_off + obj.len;
                    const rest = std.mem.trimStart(u8, text[next_pos..], " \t\n\r");
                    if (std.mem.startsWith(u8, rest, CTRL_TOOL_CLOSE)) {
                        next_pos = text.len - rest.len + CTRL_TOOL_CLOSE.len;
                    }
                    tc.span = .{ .start = open_pos, .end = next_pos };
                    try calls.append(allocator, tc);
                    pos = next_pos;
                    continue;
                }
            }
        }

        // Unbalanced or non-canonical JSON: bound at `<ctrl4>` if present,
        // else attempt truncation salvage (`name` + `{}`).
        if (call_end.find(text, body_start, &.{.{ .lit = CTRL_TOOL_CLOSE }}, .json)) |close| {
            const raw = std.mem.trim(u8, text[body_start..close.at], " \t\n\r");
            const candidate = unwrapDoubleBraces(balancedJsonObject(raw) orelse raw);
            if (tryParseJsonToolCallWithMode(allocator, candidate, true)) |tc_in| {
                var tc = tc_in;
                tc.span = .{ .start = open_pos, .end = close.end };
                try calls.append(allocator, tc);
            }
            pos = close.end;
            continue;
        }

        // No `<ctrl4>` close: truncated or over-deep call — tagged `.cut` / `.unreadable`
        // so post-parser owners never execute it.
        if (truncatedJsonCallNameUnchecked(after)) |name| {
            const name_owned = try allocator.dupe(u8, name);
            errdefer allocator.free(name_owned);
            const args_owned = try allocator.dupe(u8, "{}");
            const over_deep = !json_text.checkNestingDepth(after, json_text.MAX_JSON_NESTING_DEPTH);
            try calls.append(allocator, .{
                .name = name_owned,
                .arguments = args_owned,
                .read = if (over_deep) .unreadable else .cut,
                .inferred = false,
                .span = .{ .start = open_pos, .end = text.len },
            });
            break;
        }

        pos = body_start;
    }
}

// ── tests ──

test "parseToolCalls: control-tag single and multiple calls with reasoning and prose" {
    const allocator = testing.allocator;
    {
        const text = "<ctrl1>Need weather.<ctrl2>Checking.<ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}<ctrl4><ctrl100>";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 1), calls.len);
        try testing.expectEqualStrings("get_weather", calls[0].name);
        try testing.expect(!calls[0].inferred);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings("Paris", parsed.value.object.get("city").?.string);
    }
    {
        const text = "<ctrl3>{\"name\":\"alpha\",\"arguments\":{\"x\":1}}<ctrl4><ctrl3>{\"name\":\"beta\",\"arguments\":{}}<ctrl4>";
        const calls = (try parseToolCalls(allocator, text)).?;
        defer freeParsedCalls(calls);
        try testing.expectEqual(@as(usize, 2), calls.len);
        try testing.expectEqualStrings("alpha", calls[0].name);
        try testing.expectEqualStrings("beta", calls[1].name);
        try testing.expectEqualStrings("{}", calls[1].arguments);
    }
}

test "parseToolCalls: control-tag string payload containing literal ctrl markers parses intact" {
    const allocator = testing.allocator;
    const text = "<ctrl3>{\"name\":\"write_file\",\"arguments\":{\"content\":\"markers <ctrl2> <ctrl3> <ctrl4>\"}}<ctrl4>";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write_file", calls[0].name);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, calls[0].arguments, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("markers <ctrl2> <ctrl3> <ctrl4>", parsed.value.object.get("content").?.string);
}

test "parseToolCalls: truncated control-tag call salvages name with empty args" {
    const allocator = testing.allocator;
    const text = "<ctrl3>{\"name\":\"write_file\",\"arguments\":{\"path\":\"/tmp/a\",\"content\":\"partial";
    const calls = (try parseToolCalls(allocator, text)).?;
    defer freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqualStrings("write_file", calls[0].name);
    try testing.expectEqualStrings("{}", calls[0].arguments);
    try testing.expectEqual(ReadStatus.cut, calls[0].read);
    try testing.expect(!calls[0].inferred);
}

test "parseToolCalls: unclosed over-deep control-tag call is marked unreadable" {
    const allocator = testing.allocator;
    const open130: [130]u8 = @splat('[');
    const text = "<ctrl3>{\"name\":\"edit_file\",\"arguments\":{\"edits\":" ++ open130;
    const calls = (try parseToolCalls(allocator, text)) orelse return error.ExpectedUnreadableCall;
    defer freeParsedCalls(calls);
    try testing.expectEqual(@as(usize, 1), calls.len);
    try testing.expectEqual(ReadStatus.unreadable, calls[0].read);
}
