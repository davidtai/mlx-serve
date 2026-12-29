//! The JSON type of an argument that a dialect carries as raw text between tags. The text has no type of its own,
//! so the declared one decides, here and once: what a guess loses, no later step can bring back.

const std = @import("std");
const json_text = @import("../../../sdk/util/json_text.zig");
const schema = @import("schema.zig");
const testing = std.testing;

/// The tools of the request. Without them, with autocorrect off, or if the text does not fit the declared type, the
/// dialect's guess stands.
pub const Declared = struct {
    tools: []const std.json.Value = &.{},

    fn property(self: Declared, tool: []const u8, key: []const u8) ?std.json.Value {
        const props = schema.toolPropertiesFor(self.tools, tool) orelse return null;
        return props.get(key);
    }
};

/// How a dialect reads a value whose type is not declared.
pub const Guess = enum {
    /// true, false, null and numbers; all else is text (Qwen XML, `<invoke>`).
    literal,
    /// Everything that parses as JSON (ATEM, DSML without its string mark).
    json,
    /// Always text (GLM, Hunyuan, MiniCPM5, XML elements).
    text,
};

/// The value of `raw` for `key` of `tool`. It may borrow from `raw`. Numbers keep their digits.
pub fn fromText(
    arena: std.mem.Allocator,
    raw: []const u8,
    declared: Declared,
    tool: []const u8,
    key: []const u8,
    guess: Guess,
) std.mem.Allocator.Error!std.json.Value {
    const word = std.mem.trim(u8, raw, " \t\r\n");
    const is_null = std.mem.eql(u8, word, "null");
    const property = declared.property(tool, key);
    if (property) |prop| {
        if (is_null and schema.allows(prop, "null")) return .null;
        if (schema.declaredJsonType(prop)) |want| {
            if (std.mem.eql(u8, want, "string")) return .{ .string = raw };
            if (schema.isModelledType(want)) {
                if (is_null) return .null;
                const inner = try unquoted(arena, word);
                const text = std.mem.trim(u8, inner orelse word, " \t\r\n");
                const is_number = std.mem.eql(u8, want, "integer") or std.mem.eql(u8, want, "number");
                if (is_number and json_text.isJsonNumber(text)) return .{ .number_string = text };
                // The arena owns the documents behind a container.
                var docs: std.ArrayList(std.json.Parsed(std.json.Value)) = .empty;
                if (try schema.coerceValueToType(arena, .{ .string = text }, want, &docs)) |v| return v;
                if (inner) |content| return .{ .string = content };
                // Nothing of the declared type: the dialect's guess stands.
            }
        }
    }
    const value = try guessed(arena, raw, word, guess);
    // Where a string is allowed beside other types, `3`, `true` and `null` are valid as the text that they are.
    return switch (value) {
        .null, .bool, .number_string => if (property != null and schema.allows(property.?, "string")) .{ .string = raw } else value,
        else => value,
    };
}

fn guessed(arena: std.mem.Allocator, raw: []const u8, word: []const u8, guess: Guess) std.mem.Allocator.Error!std.json.Value {
    switch (guess) {
        .text => return .{ .string = raw },
        .literal => {
            if (std.mem.eql(u8, word, "null")) return .null;
            if (std.mem.eql(u8, word, "true")) return .{ .bool = true };
            if (std.mem.eql(u8, word, "false")) return .{ .bool = false };
            return if (json_text.isJsonNumber(word)) .{ .number_string = word } else .{ .string = raw };
        },
        .json => return json_text.parseFromSliceLeakyMaxDepth(
            std.json.Value,
            arena,
            raw,
            .{ .parse_numbers = false },
            json_text.MAX_JSON_NESTING_DEPTH - 1,
        ) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => .{ .string = raw },
        },
    }
}

/// The content of `word` if it is one complete JSON string. Models put quotes around a value of another type, too:
/// `"[1]"` for an array, `"3"` for an integer.
fn unquoted(arena: std.mem.Allocator, word: []const u8) std.mem.Allocator.Error!?[]const u8 {
    if (word.len < 2 or word[0] != '"' or word[word.len - 1] != '"') return null;
    return json_text.parseFromSliceLeaky([]const u8, arena, word, .{}) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => null,
    };
}

/// `fromText` as JSON behind `out`.
pub fn append(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    raw: []const u8,
    declared: Declared,
    tool: []const u8,
    key: []const u8,
    guess: Guess,
) std.mem.Allocator.Error!void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    switch (try fromText(arena.allocator(), raw, declared, tool, key, guess)) {
        .string => |s| try json_text.appendJsonString(allocator, out, s),
        else => |v| try out.appendSlice(allocator, try std.json.Stringify.valueAlloc(arena.allocator(), v, .{})),
    }
}

// ── tests ──

test "arg_type: the declared type decides, not the spelling and not the dialect" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const declared: Declared = .{ .tools = try std.json.parseFromSliceLeaky([]const std.json.Value, arena,
        \\[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{
        \\  "s":{"type":"string"},"sn":{"type":["string","null"]},"un":{"anyOf":[{"type":"string"},{"type":"null"}]},
        \\  "i":{"type":"integer"},"n":{"type":"number"},"b":{"type":"boolean"},"a":{"type":"array"},"o":{"type":"object"}}}}}]
    , .{}) };
    const cases = [_]struct { key: []const u8, raw: []const u8, want: []const u8 }{
        .{ .key = "s", .raw = "null", .want = "\"null\"" },
        .{ .key = "s", .raw = " 42 ", .want = "\" 42 \"" },
        .{ .key = "s", .raw = "0.30", .want = "\"0.30\"" },
        .{ .key = "s", .raw = "[1]", .want = "\"[1]\"" },
        .{ .key = "s", .raw = "\"x\"", .want = "\"\\\"x\\\"\"" },
        .{ .key = "sn", .raw = "null", .want = "null" },
        .{ .key = "sn", .raw = "nullable", .want = "\"nullable\"" },
        .{ .key = "un", .raw = "\nnull\n", .want = "null" },
        .{ .key = "i", .raw = "12345678901234567890", .want = "12345678901234567890" },
        .{ .key = "i", .raw = "null", .want = "null" },
        .{ .key = "i", .raw = "many", .want = "\"many\"" },
        .{ .key = "n", .raw = " 0.30 ", .want = "0.30" },
        .{ .key = "b", .raw = "False", .want = "false" },
        .{ .key = "a", .raw = "[1.10, 2]", .want = "[1.10,2]" },
        .{ .key = "a", .raw = "none", .want = "\"none\"" },
        .{ .key = "o", .raw = "{\"k\":0.30}", .want = "{\"k\":0.30}" },
    };
    for (cases) |c| for (std.enums.values(Guess)) |guess| {
        const got = try std.json.Stringify.valueAlloc(arena, try fromText(arena, c.raw, declared, "f", c.key, guess), .{});
        testing.expectEqualStrings(c.want, got) catch |err| {
            std.debug.print("[{s}] {s} as {t}\n", .{ c.key, c.raw, guess });
            return err;
        };
    };
}

test "arg_type: text that does not fit the declared type keeps the dialect's guess" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const declared: Declared = .{ .tools = try std.json.parseFromSliceLeaky([]const std.json.Value, arena,
        \\[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{
        \\  "i":{"type":"integer"},"a":{"type":"array"}}}}}]
    , .{}) };
    const cases = [_]struct { key: []const u8, raw: []const u8, literal: []const u8, json: []const u8, text: []const u8 }{
        .{ .key = "i", .raw = "true", .literal = "true", .json = "true", .text = "\"true\"" },
        .{ .key = "a", .raw = "{\"k\":1}", .literal = "\"{\\\"k\\\":1}\"", .json = "{\"k\":1}", .text = "\"{\\\"k\\\":1}\"" },
        .{ .key = "a", .raw = "3", .literal = "3", .json = "3", .text = "\"3\"" },
        .{ .key = "i", .raw = "\"true\"", .literal = "\"true\"", .json = "\"true\"", .text = "\"true\"" },
    };
    for (cases) |c| {
        inline for (.{ .literal, .json, .text }) |guess| {
            const got = try std.json.Stringify.valueAlloc(arena, try fromText(arena, c.raw, declared, "f", c.key, guess), .{});
            try testing.expectEqualStrings(@field(c, @tagName(guess)), got);
        }
    }
}

test "arg_type: without a declared type each dialect keeps its guess" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const cases = [_]struct { raw: []const u8, literal: []const u8, json: []const u8, text: []const u8 }{
        .{ .raw = "null", .literal = "null", .json = "null", .text = "\"null\"" },
        .{ .raw = "0.30", .literal = "0.30", .json = "0.30", .text = "\"0.30\"" },
        .{ .raw = "[1]", .literal = "\"[1]\"", .json = "[1]", .text = "\"[1]\"" },
        .{ .raw = "0755", .literal = "\"0755\"", .json = "\"0755\"", .text = "\"0755\"" },
        .{ .raw = "plain", .literal = "\"plain\"", .json = "\"plain\"", .text = "\"plain\"" },
    };
    for (cases) |c| {
        inline for (.{ .literal, .json, .text }) |guess| {
            const got = try std.json.Stringify.valueAlloc(arena, try fromText(arena, c.raw, .{}, "f", "k", guess), .{});
            try testing.expectEqualStrings(@field(c, @tagName(guess)), got);
        }
    }
}
