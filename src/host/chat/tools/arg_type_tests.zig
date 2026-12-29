//! Argument text that fits its declared type gives the same value in every tag format, and numbers keep their digits
//! (quicksilver #2057). For JSON text of another type see `arg_type.zig`.

const std = @import("std");
const testing = std.testing;
const parse = @import("parse.zig");
const schema = @import("schema.zig");

const TOOLS =
    \\[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{
    \\  "s":{"type":"string"},"sn":{"type":["string","null"]},"in":{"type":["integer","null"]},"i":{"type":"integer"},
    \\  "n":{"type":"number"},"b":{"type":"boolean"},"a":{"type":"array"},"o":{"type":"object"},
    \\  "si":{"type":["string","integer"]},"is":{"type":["integer","string"]},"sb":{"type":["string","boolean"]},
    \\  "sm":{"type":["string","number","null"]},"us":{"anyOf":[{"type":"integer"},{"type":"string"}]}}}}}]
;

/// A call of `f` with one argument: `open`, the key, `mid`, the value, `close` (`KEY` in `close` is the key).
const Form = struct { label: []const u8, open: []const u8, mid: []const u8, close: []const u8 };
const forms = [_]Form{
    .{ .label = "qwen xml", .open = "<tool_call>\n<function=f>\n<parameter=", .mid = ">\n", .close = "\n</parameter>\n</function>\n</tool_call>" },
    .{ .label = "atem", .open = "<atem:invoke name=\"f\"><atem:parameter name=\"", .mid = "\">", .close = "</atem:parameter></atem:invoke>" },
    .{ .label = "invoke", .open = "<invoke name=\"f\"><parameter name=\"", .mid = "\">", .close = "</parameter></invoke>" },
    .{ .label = "dsml without its mark", .open = "<｜DSML｜invoke name=\"f\"><｜DSML｜parameter name=\"", .mid = "\">", .close = "</｜DSML｜parameter></｜DSML｜invoke>" },
    .{ .label = "glm", .open = "<tool_call>f<arg_key>", .mid = "</arg_key><arg_value>", .close = "</arg_value></tool_call>" },
    .{ .label = "hunyuan", .open = "<tool_calls:x><tool_call:x>f<tool_sep:x><arg_key:x>", .mid = "</arg_key:x><arg_value:x>", .close = "</arg_value:x></tool_call:x></tool_calls:x>" },
    .{ .label = "minicpm", .open = "<function name=\"f\"><param name=\"", .mid = "\">", .close = "</param></function>" },
    .{ .label = "tag name", .open = "<tool_f><", .mid = ">", .close = "</KEY></tool_f>" },
    .{ .label = "elements, name last", .open = "<tool_calls><", .mid = ">", .close = "</KEY><tool_name>f</tool_name></tool_calls>" },
};

const Value = struct { key: []const u8, text: []const u8, want: []const u8 };
const values = [_]Value{
    .{ .key = "s", .text = "null", .want = "\"null\"" },
    .{ .key = "s", .text = "true", .want = "\"true\"" },
    .{ .key = "s", .text = " 42 ", .want = "\" 42 \"" },
    .{ .key = "s", .text = "0.30", .want = "\"0.30\"" },
    .{ .key = "s", .text = "[1, 2]", .want = "\"[1, 2]\"" },
    .{ .key = "s", .text = "{\"a\":1}", .want = "\"{\\\"a\\\":1}\"" },
    .{ .key = "s", .text = "\"x\"", .want = "\"\\\"x\\\"\"" },
    .{ .key = "sn", .text = "null", .want = "null" },
    .{ .key = "sn", .text = "nulls", .want = "\"nulls\"" },
    .{ .key = "in", .text = "null", .want = "null" },
    .{ .key = "i", .text = "12345678901234567890", .want = "12345678901234567890" },
    .{ .key = "n", .text = "0.30", .want = "0.30" },
    .{ .key = "b", .text = "False", .want = "false" },
    .{ .key = "a", .text = "[1.10, \"x\"]", .want = "[1.10,\"x\"]" },
    .{ .key = "o", .text = "{\"k\": 0.30}", .want = "{\"k\":0.30}" },
    // Where a string is allowed beside another type, the text is valid as it is; only a bare null can be the null.
    .{ .key = "si", .text = "3", .want = "\"3\"" },
    .{ .key = "is", .text = "3", .want = "\"3\"" },
    .{ .key = "us", .text = "3", .want = "\"3\"" },
    .{ .key = "si", .text = "null", .want = "\"null\"" },
    .{ .key = "sb", .text = "true", .want = "\"true\"" },
    .{ .key = "sm", .text = "0.30", .want = "\"0.30\"" },
    .{ .key = "sm", .text = "null", .want = "null" },
    // The same values in quotes. Only a declared string keeps them.
    .{ .key = "s", .text = "\"[1]\"", .want = "\"\\\"[1]\\\"\"" },
    .{ .key = "a", .text = "\"[1.10]\"", .want = "[1.10]" },
    .{ .key = "a", .text = "\"[\\\"x\\\"]\"", .want = "[\"x\"]" },
    .{ .key = "o", .text = "\"{\\\"k\\\":0.30}\"", .want = "{\"k\":0.30}" },
    .{ .key = "i", .text = "\"12345678901234567890\"", .want = "12345678901234567890" },
    .{ .key = "n", .text = " \"0.30\" ", .want = "0.30" },
    .{ .key = "b", .text = "\"true\"", .want = "true" },
    // A null in quotes is never the JSON null, and text that does not fit stays text. A second pair of quotes is content.
    .{ .key = "in", .text = "\"null\"", .want = "\"null\"" },
    .{ .key = "i", .text = "\"many\"", .want = "\"many\"" },
    .{ .key = "i", .text = "\"3", .want = "\"\\\"3\"" },
    .{ .key = "a", .text = "\"a\", \"b\"", .want = "\"\\\"a\\\", \\\"b\\\"\"" },
    .{ .key = "a", .text = "\"\\\"[1]\\\"\"", .want = "\"\\\"[1]\\\"\"" },
};

fn freeCalls(calls: []parse.ParsedToolCall) void {
    for (calls) |tc| {
        testing.allocator.free(tc.name);
        testing.allocator.free(tc.arguments);
    }
    testing.allocator.free(calls);
}

test "tool arguments: one text and one declared type give one value in every tag format" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var failed: u32 = 0;
    for (forms) |f| for (values) |v| {
        const close = try std.mem.replaceOwned(u8, arena, f.close, "KEY", v.key);
        const text = try std.mem.concat(arena, u8, &.{ f.open, v.key, f.mid, v.text, close });
        const want = try std.fmt.allocPrint(arena, "{{\"{s}\":{s}}}", .{ v.key, v.want });
        const calls = (try parse.parseToolCallsFor(testing.allocator, text, true, TOOLS)) orelse return error.NoCall;
        defer freeCalls(calls);
        const parsed = try arena.dupe(u8, calls[0].arguments);
        // The step for JSON bodies has nothing left to change.
        try schema.coerceToolArgsToSchema(testing.allocator, calls, TOOLS);
        if (std.mem.eql(u8, parsed, want) and std.mem.eql(u8, calls[0].arguments, want) and calls[0].read == .whole) continue;
        failed += 1;
        std.debug.print("\n[{s}] {s}: got {s}, then {s}, expected {s}\n", .{ f.label, text, parsed, calls[0].arguments, want });
    };
    try testing.expectEqual(@as(u32, 0), failed);
}

test "tool arguments: a list in quotes that is too deep makes the ATEM call unreadable" {
    const open = "<atem:invoke name=\"f\"><atem:parameter name=\"a\">\"";
    const close = "\"</atem:parameter></atem:invoke>";
    const calls = (try parse.parseToolCallsFor(testing.allocator, open ++ @as([300]u8, @splat('[')) ++ @as([300]u8, @splat(']')) ++ close, true, TOOLS)) orelse return error.NoCall;
    defer freeCalls(calls);
    try testing.expectEqual(parse.ReadStatus.unreadable, calls[0].read);
}

test "tool arguments: a quoted null stays text and a JSON null stays null, also where the schema allows both" {
    const cases = [_][2][]const u8{
        .{ "<tool_call>{\"name\":\"f\",\"arguments\":{\"sn\":\"null\"}}</tool_call>", "{\"sn\":\"null\"}" },
        .{ "<tool_call>{\"name\":\"f\",\"arguments\":{\"sn\":null}}</tool_call>", "{\"sn\":null}" },
        .{ "<tool_call>{\"name\":\"f\",\"arguments\":{\"s\":null}}</tool_call>", "{\"s\":null}" },
        .{ "<|tool_call>call:f{sn:<|\"|>null<|\"|>}<tool_call|>", "{\"sn\":\"null\"}" },
        .{ "<｜DSML｜invoke name=\"f\"><｜DSML｜parameter name=\"sn\" string=\"true\">null</｜DSML｜parameter></｜DSML｜invoke>", "{\"sn\":\"null\"}" },
        .{ "<｜DSML｜invoke name=\"f\"><｜DSML｜parameter name=\"sn\" string=\"false\">null</｜DSML｜parameter></｜DSML｜invoke>", "{\"sn\":null}" },
    };
    for (cases) |c| {
        const calls = (try parse.parseToolCallsFor(testing.allocator, c[0], true, TOOLS)) orelse return error.NoCall;
        defer freeCalls(calls);
        try schema.coerceToolArgsToSchema(testing.allocator, calls, TOOLS);
        try testing.expectEqualStrings(c[1], calls[0].arguments);
    }
}

test "tool arguments: a number keeps its digits without a declared type" {
    const cases = [_][2][]const u8{
        .{ "<tool_call>{\"name\":\"f\",\"arguments\":{\"v\":0.30,\"l\":[1.10]}}</tool_call>", "{\"v\":0.30,\"l\":[1.10]}" },
        .{ "<tool_call>{\"name\":\"f\",\"v\":12345678901234567890}</tool_call>", "{\"v\":12345678901234567890}" },
        .{ "<tool_call>{\"name\":\"f\",\"arguments\":{\"v\":0.30,\"s\":\"a\nb\"}}</tool_call>", "{\"v\":0.30,\"s\":\"a\\nb\"}" },
        .{ "[{\"name\":\"f\",\"arguments\":{\"v\":0.30}}]", "{\"v\":0.30}" },
        .{ "<ctrl3>{\"name\":\"f\",\"arguments\":{\"v\":0.30}}<ctrl4>", "{\"v\":0.30}" },
        .{ "f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"v\":0.30}}<|end_message|>", "{\"v\":0.30}" },
        .{ "<|tool_call_start|>[f(v=0.30, i=12345678901234567890)]<|tool_call_end|>", "{\"v\":0.30,\"i\":12345678901234567890}" },
        .{ "<|tool_call>call:f{\"s\":\"a\nb\",\"v\":0.30}<tool_call|>", "{\"s\":\"a\\nb\",\"v\":0.30}" },
        .{ "<atem:invoke name=\"f\"><atem:parameter name=\"v\">[0.30]</atem:parameter></atem:invoke>", "{\"v\":[0.30]}" },
        .{ "<invoke name=\"f\"><parameter name=\"v\">0.30</parameter></invoke>", "{\"v\":0.30}" },
    };
    for (cases) |c| {
        const calls = (try parse.parseToolCalls(testing.allocator, c[0])) orelse return error.NoCall;
        defer freeCalls(calls);
        try testing.expectEqualStrings(c[1], calls[0].arguments);
    }
}

test "tool arguments: the hoist and the coercion of a JSON body keep the digits" {
    const tools =
        \\[{"type":"function","function":{"name":"f","parameters":{"type":"object","required":["path"],"properties":{
        \\  "path":{"type":"string"},"edits":{"type":"array"},"rev":{"type":"string"},"n":{"type":"number"},
        \\  "i":{"type":"integer"},"a":{"type":"array"}}}}}]
    ;
    const text = "<tool_call>{\"name\":\"f\",\"arguments\":{\"edits\":[{\"o\":\"x\",\"path\":\"p\"}],\"rev\":0.30,\"n\":\"0.30\",\"i\":\"12345678901234567890\",\"a\":\"[1.10]\"}}</tool_call>";
    const calls = (try parse.parseToolCallsFor(testing.allocator, text, true, tools)) orelse return error.NoCall;
    defer freeCalls(calls);
    try schema.hoistMisplacedRequiredParams(testing.allocator, calls, tools);
    try schema.coerceToolArgsToSchema(testing.allocator, calls, tools);
    try testing.expectEqualStrings("{\"edits\":[{\"o\":\"x\"}],\"rev\":\"0.30\",\"n\":0.30,\"i\":12345678901234567890,\"a\":[1.10],\"path\":\"p\"}", calls[0].arguments);
}

test "tool arguments: a buried fraction is not hoisted into an integer" {
    const tools =
        \\[{"type":"function","function":{"name":"f","parameters":{"type":"object","required":["i"],"properties":{"i":{"type":"integer"},"edits":{"type":"array"}}}}}]
    ;
    const text = "<tool_call>{\"name\":\"f\",\"arguments\":{\"edits\":[{\"i\":3.7}]}}</tool_call>";
    const calls = (try parse.parseToolCalls(testing.allocator, text)) orelse return error.NoCall;
    defer freeCalls(calls);
    try schema.hoistMisplacedRequiredParams(testing.allocator, calls, tools);
    try testing.expectEqualStrings("{\"edits\":[{\"i\":3.7}]}", calls[0].arguments);
}

test "tool arguments: null contradicts a declared string that does not allow it" {
    const cases = [_]struct { args: []const u8, ok: bool }{
        .{ .args = "{\"s\":null}", .ok = false },
        .{ .args = "{\"sn\":null}", .ok = true },
        .{ .args = "{\"i\":null}", .ok = true },
    };
    for (cases) |c| {
        const call: parse.ParsedToolCall = .{ .name = "f", .arguments = c.args, .read = .whole, .span = .{ .start = 0, .end = 0 } };
        try testing.expectEqual(c.ok, schema.toolCallConformsToSchema(testing.allocator, call, TOOLS));
    }
}
