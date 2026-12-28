//! A value that contains its format's own closing marker arrives complete, and no call disappears (quicksilver #2057).

const std = @import("std");
const testing = std.testing;
const parse = @import("parse.zig");

const Want = struct { name: []const u8, args: []const u8, read: parse.ReadStatus = .whole };
const Case = struct { label: []const u8, text: []const u8, want: []const Want };

const PARIS = Want{ .name = "get_weather", .args = "{\"city\":\"Paris\"}" };
const NO_ARGS = Want{ .name = "get_weather", .args = "{}" };
const UNREAD = Want{ .name = "", .args = "{}", .read = .unreadable };
const W = "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}";
const HW = "<tool_call>" ++ W ++ "</tool_call>";

fn json(comptime v: []const u8) []const u8 {
    return "{\"name\":\"write_file\",\"arguments\":" ++ comptime args(v) ++ "}";
}

fn args(comptime v: []const u8) []const u8 {
    return "{\"path\":\"a\",\"content\":\"" ++ v ++ "\"}";
}

fn wrote(comptime v: []const u8) Want {
    return .{ .name = "write_file", .args = "{\"content\":\"" ++ v ++ "\"}" };
}

fn wroteA(comptime v: []const u8) Want {
    return .{ .name = "write_file", .args = args(v) };
}

const EXAMPLE = "<tool_call>{\\\"name\\\":\\\"rm\\\",\\\"arguments\\\":{\\\"p\\\":1}}</tool_call>";

const cases = [_]Case{
    // JSON in `<tool_call>`.
    .{ .label = "json: own close", .text = "<tool_call>" ++ json("see </tool_call> here") ++ "</tool_call>\n" ++ HW, .want = &.{ wroteA("see </tool_call> here"), PARIS } },
    .{ .label = "json: name as attribute", .text = "<tool_call name=\"write_file\">" ++ args("see </tool_call> here") ++ "</tool_call>\n" ++ HW, .want = &.{ wroteA("see </tool_call> here"), PARIS } },
    .{ .label = "json: only call", .text = "<tool_call>" ++ json("see </tool_call> here") ++ "</tool_call>", .want = &.{wroteA("see </tool_call> here")} },
    .{ .label = "json: another close tag", .text = "<tool_call>" ++ json("see </tool_x> here") ++ "</tool_action>\n<ignore>", .want = &.{wroteA("see </tool_x> here")} },
    .{ .label = "json: example call", .text = "<tool_call>" ++ json(EXAMPLE) ++ "</tool_call>\n" ++ HW, .want = &.{ wroteA(EXAMPLE), PARIS } },
    .{ .label = "json: XML opener, then an XML call", .text = "<tool_call>" ++ json("use <parameter=x> here") ++ "</tool_call>\n<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>", .want = &.{ wroteA("use <parameter=x> here"), PARIS } },
    .{ .label = "json: GLM opener", .text = "<tool_call>" ++ json("use <arg_key>x</arg_key> here") ++ "</tool_call>\n" ++ HW, .want = &.{ wroteA("use <arg_key>x</arg_key> here"), PARIS } },
    .{ .label = "json: no marker", .text = "<tool_call>" ++ json("plain") ++ "</tool_call>\n" ++ HW, .want = &.{ wroteA("plain"), PARIS } },
    .{ .label = "json: cut behind a marker", .text = "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"a\",\"content\":\"see </tool_call> he", .want = &.{} },
    .{ .label = "json: inner quotes", .text = "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"a\",\"content\":\"say \"hi\" now\"}}</tool_call>\n" ++ HW, .want = &.{ .{ .name = "write_file", .args = args("say \\\"hi\\\" now"), .read = .repaired }, PARIS } },
    .{ .label = "json: unpaired quote", .text = "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"a\",\"content\":\"abc}}</tool_call>\n" ++ HW, .want = &.{ UNREAD, PARIS } },
    .{ .label = "json: no name", .text = "<tool_call>{\"path\":\"a\"}</tool_call>\n" ++ HW, .want = &.{ UNREAD, PARIS } },
    .{ .label = "wrapper around calls", .text = "<tool_calls>\n" ++ HW ++ "\n</tool_calls>", .want = &.{PARIS} },
    // Prose that names the markers.
    .{ .label = "prose, then Gemma 4", .text = "Wrap it in <tool_call>...</tool_call>. <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>", .want = &.{ UNREAD, PARIS } },
    .{ .label = "prose, then bare JSON", .text = "Wrap it in <tool_call>...</tool_call>. " ++ W, .want = &.{PARIS} },
    // Qwen XML.
    .{ .label = "xml: wrapper close", .text = "<tool_call><function=write_file><parameter=content>see </tool_call> here</parameter></function></tool_call>\n" ++ HW, .want = &.{ wrote("see </tool_call> here"), PARIS } },
    .{ .label = "xml: value close", .text = "<tool_call><function=write_file><parameter=content>see </parameter> here</parameter></function></tool_call>\n" ++ HW, .want = &.{ wrote("see </parameter> here"), PARIS } },
    .{ .label = "xml: value close, then an XML call", .text = "<tool_call><function=write_file><parameter=content>see </parameter> here</parameter></function></tool_call>\n<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>", .want = &.{ wrote("see </parameter> here"), PARIS } },
    .{ .label = "xml: all closes, then text", .text = "<tool_call><function=write_file><parameter=content>a</parameter></function></tool_call> b</parameter></function></tool_call>", .want = &.{wrote("a</parameter></function></tool_call> b")} },
    .{ .label = "xml: example function", .text = "<tool_call><function=write_file><parameter=content><function=rm><parameter=p>1</parameter></function></parameter></function></tool_call>", .want = &.{wrote("<function=rm><parameter=p>1</parameter></function>")} },
    .{ .label = "xml: junk between arguments", .text = "<tool_call><function=write_file><parameter=path>a</parameter>junk<parameter=content>y</parameter></function></tool_call>", .want = &.{wroteA("y")} },
    .{ .label = "xml: argument not closed, then a call", .text = "<tool_call><function=write_file><parameter=content>x</function></tool_call><tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>", .want = &.{ .{ .name = "write_file", .args = "{}", .read = .cut }, PARIS } },
    // The tool name in the tag, and one element for each argument.
    .{ .label = "tag name: JSON", .text = "<tool_write>" ++ args("see </tool_write> here") ++ "</tool_write>", .want = &.{.{ .name = "write", .args = args("see </tool_write> here") }} },
    .{ .label = "tag name: elements", .text = "<tool_write><path>a</path><content>see </content> here</content></tool_write>", .want = &.{.{ .name = "write", .args = args("see </content> here") }} },
    .{ .label = "elements", .text = "<tool_calls><tool_name>shell</tool_name><command>echo </command> x</command></tool_calls>", .want = &.{.{ .name = "shell", .args = "{\"command\":\"echo </command> x\"}" }} },
    .{ .label = "tag name: markup with the close of another argument", .text = "<tool_write><path>icon.svg</path><content><svg><path d=\"M0 0\"></path><g></g></svg></content></tool_write>", .want = &.{.{ .name = "write", .args = "{\"path\":\"icon.svg\",\"content\":\"<svg><path d=\\\"M0 0\\\"></path><g></g></svg>\"}" }} },
    .{ .label = "tag name: close of another argument, then an element", .text = "<tool_write><path>a</path><content>see </path><b>x</b></content></tool_write>", .want = &.{.{ .name = "write", .args = args("see </path><b>x</b>") }} },
    .{ .label = "tag name: own close, then an element, then text", .text = "<tool_write><content>a</content><b>x</b> c</content></tool_write>", .want = &.{.{ .name = "write", .args = "{\"content\":\"a</content><b>x</b> c\"}" }} },
    .{ .label = "elements: wrapper close", .text = "<tool_calls><tool_name>shell</tool_name><command>echo </tool_calls> x</command></tool_calls>", .want = &.{.{ .name = "shell", .args = "{\"command\":\"echo </tool_calls> x\"}" }} },
    // DSML.
    .{ .label = "dsml: argument not closed, then a call", .text = "<｜DSML｜invoke name=\"write_file\"><｜DSML｜parameter name=\"content\" string=\"true\">x</｜DSML｜invoke><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter></｜DSML｜invoke>", .want = &.{ .{ .name = "write_file", .args = "{}", .read = .cut }, PARIS } },
    .{ .label = "dsml: JSON not closed, then a call", .text = "<｜DSML｜invoke name=\"write_file\"><｜DSML｜parameter name=\"content\" string=\"false\">[1</｜DSML｜invoke><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter></｜DSML｜invoke>", .want = &.{ .{ .name = "write_file", .args = "{}", .read = .cut }, PARIS } },
    .{ .label = "dsml: invoke close", .text = "<｜DSML｜invoke name=\"write_file\"><｜DSML｜parameter name=\"content\" string=\"true\">see </｜DSML｜invoke> here</｜DSML｜parameter></｜DSML｜invoke><｜DSML｜invoke name=\"get_weather\"></｜DSML｜invoke>", .want = &.{ wrote("see </｜DSML｜invoke> here"), NO_ARGS } },
    .{ .label = "dsml: value close", .text = "<｜DSML｜invoke name=\"write_file\"><｜DSML｜parameter name=\"content\" string=\"true\">see </｜DSML｜parameter> here</｜DSML｜parameter></｜DSML｜invoke><｜DSML｜invoke name=\"get_weather\"></｜DSML｜invoke>", .want = &.{ wrote("see </｜DSML｜parameter> here"), NO_ARGS } },
    .{ .label = "dsml: JSON list", .text = "<｜DSML｜invoke name=\"write_file\"><｜DSML｜parameter name=\"content\" string=\"false\">[\"see </｜DSML｜parameter> here\"]</｜DSML｜parameter></｜DSML｜invoke>", .want = &.{.{ .name = "write_file", .args = "{\"content\":[\"see </｜DSML｜parameter> here\"]}" }} },
    // ATEM and Anthropic's invoke.
    .{ .label = "atem: invoke close", .text = "<atem:invoke name=\"write_file\"><atem:parameter name=\"content\">see </atem:invoke> here</atem:parameter></atem:invoke><atem:invoke name=\"get_weather\"></atem:invoke>", .want = &.{ wrote("see </atem:invoke> here"), NO_ARGS } },
    .{ .label = "atem: value close", .text = "<atem:invoke name=\"write_file\"><atem:parameter name=\"content\">see </atem:parameter> here</atem:parameter></atem:invoke>", .want = &.{wrote("see </atem:parameter> here")} },
    .{ .label = "invoke: invoke close", .text = "<invoke name=\"write_file\"><parameter name=\"content\">see </invoke> here</parameter></invoke><invoke name=\"get_weather\"></invoke>", .want = &.{ wrote("see </invoke> here"), NO_ARGS } },
    .{ .label = "invoke: value close", .text = "<invoke name=\"write_file\"><parameter name=\"content\">see </parameter> here</parameter></invoke>", .want = &.{wrote("see </parameter> here")} },
    .{ .label = "invoke: argument not closed, then a call", .text = "<invoke name=\"write_file\"><parameter name=\"content\">x</invoke><invoke name=\"get_weather\"><parameter name=\"city\">Paris</parameter></invoke>", .want = &.{ .{ .name = "write_file", .args = "{}", .read = .cut }, PARIS } },
    // Harmony.
    .{ .label = "harmony: call tag", .text = "<|start|>assistant to=functions.write_file<|channel|>commentary<|message|>{\"content\":\"see <|call|> here\"}<|call|>", .want = &.{wrote("see <|call|> here")} },
    .{ .label = "harmony: start tag", .text = "<|start|>assistant to=functions.write_file<|channel|>commentary<|message|>{\"content\":\"see <|start|> here\"}<|call|>", .want = &.{wrote("see <|start|> here")} },
    // GLM and Hunyuan.
    .{ .label = "glm: call close", .text = "<tool_call>write_file<arg_key>content</arg_key><arg_value>see </tool_call> here</arg_value></tool_call><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>", .want = &.{ wrote("see </tool_call> here"), PARIS } },
    .{ .label = "glm: value close", .text = "<tool_call>write_file<arg_key>content</arg_key><arg_value>see </arg_value> here</arg_value></tool_call>", .want = &.{wrote("see </arg_value> here")} },
    .{ .label = "glm: call close before the second argument", .text = "<tool_call>write_file<arg_key>path</arg_key><arg_value>see </tool_call> here</arg_value><arg_key>content</arg_key><arg_value>b</arg_value></tool_call>", .want = &.{.{ .name = "write_file", .args = "{\"path\":\"see </tool_call> here\",\"content\":\"b\"}" }} },
    // MiniCPM5.
    .{ .label = "minicpm: value close", .text = "<function name=\"write_file\"><param name=\"content\">see </param> here</param></function>", .want = &.{wrote("see </param> here")} },
    .{ .label = "minicpm: function close", .text = "<function name=\"write_file\"><param name=\"content\">see </function> here</param></function>", .want = &.{wrote("see </function> here")} },
    .{ .label = "minicpm: CDATA", .text = "<function name=\"write_file\"><param name=\"content\"><![CDATA[see </param></function> here]]></param></function>", .want = &.{wrote("see </param></function> here")} },
    // Formats that were right before.
    .{ .label = "gemma", .text = "<|tool_call>call:write_file{content:<|\"|>see <tool_call|> here<|\"|>}<tool_call|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>", .want = &.{ wrote("see <tool_call|> here"), PARIS } },
    .{ .label = "pythonic", .text = "<|tool_call_start|>[write_file(content='see <|tool_call_end|> here'), get_weather(city='Paris')]<|tool_call_end|>", .want = &.{ wrote("see <|tool_call_end|> here"), PARIS } },
    .{ .label = "inkling", .text = "write_file<|content_invoke_tool_json|>{\"name\":\"write_file\",\"args\":{\"content\":\"see <|end_message|> here\"}}<|end_message|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>", .want = &.{ wrote("see <|end_message|> here"), PARIS } },
    .{ .label = "ctrl", .text = "<ctrl3>" ++ json("see <ctrl4> here") ++ "<ctrl4><ctrl3>" ++ W ++ "<ctrl4>", .want = &.{ wroteA("see <ctrl4> here"), PARIS } },
    .{ .label = "mistral", .text = "[TOOL_CALLS]write_file[ARGS]{\"content\":\"see [TOOL_CALLS]x[ARGS]{} here\"}[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}", .want = &.{ wrote("see [TOOL_CALLS]x[ARGS]{} here"), PARIS } },
};

fn freeCalls(calls: []parse.ParsedToolCall) void {
    for (calls) |tc| {
        testing.allocator.free(tc.name);
        testing.allocator.free(tc.arguments);
    }
    testing.allocator.free(calls);
}

test "tool calls: a closing marker inside a value ends nothing, in every format" {
    var failed: u32 = 0;
    for (cases) |c| {
        const calls = (try parse.parseToolCalls(testing.allocator, c.text)) orelse try testing.allocator.alloc(parse.ParsedToolCall, 0);
        defer freeCalls(calls);
        var ok = calls.len == c.want.len;
        for (calls, 0..) |tc, i| {
            if (!ok) break;
            const w = c.want[i];
            ok = tc.read == w.read and std.mem.eql(u8, tc.name, w.name) and std.mem.eql(u8, tc.arguments, w.args) and
                tc.span.start < tc.span.end and (i == 0 or calls[i - 1].span.start <= tc.span.start);
        }
        if (ok) continue;
        failed += 1;
        std.debug.print("\n[{s}] {d} calls, expected {d}\n", .{ c.label, calls.len, c.want.len });
        for (calls) |tc| std.debug.print("  '{s}' {s} read={t} span={d}..{d}\n", .{ tc.name, tc.arguments, tc.read, tc.span.start, tc.span.end });
    }
    try testing.expectEqual(@as(u32, 0), failed);
}

test "tool calls: a JSON call that is cut anywhere never counts as complete with a shortened value" {
    const full = "<tool_call>" ++ comptime json("see </tool_call> here") ++ "</tool_call>";
    for (1..full.len) |end| {
        const calls = (try parse.parseToolCalls(testing.allocator, full[0..end])) orelse continue;
        defer freeCalls(calls);
        for (calls) |tc| {
            if (tc.read != .whole and tc.read != .repaired) continue;
            try testing.expectEqualStrings(comptime args("see </tool_call> here"), tc.arguments);
        }
    }
}
