//! The one search for the end of a tool call, or of a value in it. A value may contain its own closing marker
//! (quicksilver #2057), so a dialect gives the kind of text beside the markers and never searches on its own.

const std = @import("std");
const testing = std.testing;

pub const Hit = struct { at: usize, end: usize };

pub const Tag = struct {
    lit: []const u8,
    rest: Rest = .exact,

    const Rest = enum {
        exact,
        /// `>` or `:name>` (GLM, Hunyuan).
        suffix,
        /// Word characters, then `>`.
        word,
        /// A name without `<` or a line break, then `>`.
        name,
        /// A space and attributes, then `>`.
        attrs,
    };

    fn endAt(tag: Tag, text: []const u8, at: usize) ?usize {
        if (!std.mem.startsWith(u8, text[at..], tag.lit)) return null;
        var i = at + tag.lit.len;
        switch (tag.rest) {
            .exact => return i,
            .suffix => {
                if (i < text.len and text[i] == '>') return i + 1;
                if (i >= text.len or text[i] != ':') return null;
                i += 1;
                const name = i;
                while (i < text.len and (isWord(text[i]) or text[i] == '-')) i += 1;
                return if (i > name and i < text.len and text[i] == '>') i + 1 else null;
            },
            .word => {
                const limit = @min(text.len, i + 24);
                while (i < limit and isWord(text[i])) i += 1;
                return if (i < limit and text[i] == '>') i + 1 else null;
            },
            .name => {
                const end = std.mem.indexOfAnyPos(u8, text, i, "><\r\n") orelse return null;
                return if (text[end] == '>') end + 1 else null;
            },
            .attrs => {
                if (i >= text.len or !std.ascii.isWhitespace(text[i])) return null;
                return (std.mem.indexOfScalarPos(u8, text, i, '>') orelse return null) + 1;
            },
        }
    }
};

pub const Quote = struct { lit: []const u8, escapes: bool = true };

/// Raw text between tags: nothing marks its inside, so what follows a marker decides.
pub const Text = struct {
    /// The opener of the next argument. A marker behind it belongs to that argument.
    bound: []const Tag,
    /// What may follow a value beside the end of its call. Null: `bound`.
    next: ?[]const Tag = null,
    call_end: []const Tag = &.{},
    after_call: []const Tag = &.{},
    /// Without a marker that fits, take the last one before `bound`, not the first.
    last: bool = false,
    cdata: bool = false,
};

/// A call whose arguments are raw text: a marker inside an argument does not end it.
pub const Call = struct { arg: []const Tag, value_end: []const Tag, value: Text };

pub const Kind = union(enum) { first, json, quoted: []const Quote, text: Text, call: Call };

/// The end of the call or value that starts at `from`. All `ends` start with the same byte.
pub fn find(text: []const u8, from: usize, ends: []const Tag, kind: Kind) ?Hit {
    return switch (kind) {
        .first => firstIn(text, from, text.len, ends),
        .json => jsonEnd(text, from, ends),
        .quoted => |quotes| quotedEnd(text, from, ends, quotes),
        .text => |t| textEnd(text, from, ends, t),
        .call => |c| callEnd(text, from, ends, c),
    };
}

fn isWord(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn matchAt(text: []const u8, at: usize, tags: []const Tag) ?Hit {
    for (tags) |tag| if (tag.endAt(text, at)) |end| return .{ .at = at, .end = end };
    return null;
}

fn firstIn(text: []const u8, from: usize, to: usize, tags: []const Tag) ?Hit {
    if (tags.len == 0) return null;
    var i = from;
    while (std.mem.indexOfScalarPos(u8, text, i, tags[0].lit[0])) |at| : (i = at + 1) {
        if (at >= to) return null;
        if (matchAt(text, at, tags)) |hit| return hit;
    }
    return null;
}

fn skipSpace(text: []const u8, from: usize) usize {
    var i = from;
    while (i < text.len and std.ascii.isWhitespace(text[i])) i += 1;
    return i;
}

/// The first marker outside a string. Models also write unpaired quotes: then the strings tell nothing, and the
/// first marker counts.
fn jsonEnd(text: []const u8, from: usize, ends: []const Tag) ?Hit {
    var in_string = false;
    var paired = true;
    var inside: ?Hit = null;
    var i = from;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (matchAt(text, i, ends)) |hit| {
            if (!in_string or !paired) return hit;
            if (inside == null) inside = hit;
        }
        if (in_string and c == '\\') {
            i += 1;
        } else if (c == '"') {
            if (in_string) {
                const after = skipSpace(text, i + 1);
                paired = paired and (after == text.len or std.mem.indexOfScalar(u8, ",:}]", text[after]) != null or
                    matchAt(text, after, ends) != null);
                if (!paired and inside != null) return inside;
            }
            in_string = !in_string;
        }
    }
    return inside;
}

fn quotedEnd(text: []const u8, from: usize, ends: []const Tag, quotes: []const Quote) ?Hit {
    var open: ?Quote = null;
    var i = from;
    while (i < text.len) {
        if (open) |q| {
            if (q.escapes and text[i] == '\\') {
                i += 2;
            } else if (std.mem.startsWith(u8, text[i..], q.lit)) {
                open = null;
                i += q.lit.len;
            } else i += 1;
            continue;
        }
        if (matchAt(text, i, ends)) |hit| return hit;
        open = for (quotes) |q| {
            if (std.mem.startsWith(u8, text[i..], q.lit)) break q;
        } else null;
        i += if (open) |q| q.lit.len else 1;
    }
    return null;
}

const CDATA_OPEN = "<![CDATA[";
const CDATA_CLOSE = "]]>";

fn openCdata(text: []const u8, value_start: usize) bool {
    const at = skipSpace(text, value_start);
    return std.mem.startsWith(u8, text[at..], CDATA_OPEN) and std.mem.indexOfPos(u8, text, at, CDATA_CLOSE) == null;
}

fn textEnd(text: []const u8, value_start: usize, ends: []const Tag, t: Text) ?Hit {
    var from = value_start;
    if (t.cdata) {
        const at = skipSpace(text, from);
        if (std.mem.startsWith(u8, text[at..], CDATA_OPEN)) {
            from = (std.mem.indexOfPos(u8, text, at, CDATA_CLOSE) orelse return null) + CDATA_CLOSE.len;
        }
    }
    const bound = if (firstIn(text, from, text.len, t.bound)) |b| b.at else text.len;
    var fits: ?Hit = null;
    var other: ?Hit = null;
    var i = from;
    while (firstIn(text, i, bound, ends)) |hit| : (i = hit.end) {
        if (nextFits(text, hit.end, t)) fits = hit;
        if (other == null or t.last) other = hit;
    }
    if (fits orelse other) |hit| return hit;
    // No marker before the next opener: that opener is a part of the value, unless this call ends before it.
    if (callEndIn(text, from, bound, t) != null) return null;
    i = bound;
    while (firstIn(text, i, text.len, ends)) |hit| : (i = hit.end) {
        if (nextFits(text, hit.end, t)) return hit;
        if (other == null) other = hit;
    }
    return other;
}

fn nextFits(text: []const u8, value_end: usize, t: Text) bool {
    const at = skipSpace(text, value_end);
    if (at == text.len or matchAt(text, at, t.next orelse t.bound) != null) return true;
    return callEnds(text, at, t);
}

fn callEnds(text: []const u8, at: usize, t: Text) bool {
    const call_end = matchAt(text, at, t.call_end) orelse return false;
    const after = skipSpace(text, call_end.end);
    return after == text.len or matchAt(text, after, t.after_call) != null;
}

fn callEndIn(text: []const u8, from: usize, to: usize, t: Text) ?Hit {
    var i = from;
    while (firstIn(text, i, to, t.call_end)) |hit| : (i = hit.end) if (callEnds(text, hit.at, t)) return hit;
    return null;
}

/// The end of the call whose value at `from` is not closed. The next call starts behind it.
pub fn unclosedCallEnd(text: []const u8, from: usize, t: Text) ?Hit {
    return callEndIn(text, from, text.len, t);
}

/// A body of `<key>value</key>` elements and nothing else. A value may hold any markup, so a close tag is the right
/// one if the rest of the body still reads as elements. The first such tag counts.
pub const Elements = struct {
    body: []const u8,
    /// Positions from which the rest is known not to read as elements.
    dead: std.DynamicBitSetUnmanaged,

    /// No tool has this many arguments.
    const MAX_ELEMENTS = 128;

    pub const Element = struct { key: []const u8, value: []const u8, end: usize };

    pub fn init(allocator: std.mem.Allocator, body: []const u8) std.mem.Allocator.Error!Elements {
        return .{ .body = body, .dead = try .initEmpty(allocator, body.len) };
    }

    pub fn deinit(self: *Elements, allocator: std.mem.Allocator) void {
        self.dead.deinit(allocator);
    }

    /// Only spaces are left behind `from`.
    pub fn atEnd(self: *const Elements, from: usize) bool {
        return skipSpace(self.body, from) == self.body.len;
    }

    /// The element at `from`. Null if the rest of the body does not read as elements.
    pub fn next(self: *Elements, from: usize) ?Element {
        return self.elementAt(from, 0);
    }

    fn elementAt(self: *Elements, from: usize, depth: usize) ?Element {
        const at = skipSpace(self.body, from);
        if (at == self.body.len or self.body[at] != '<' or depth == MAX_ELEMENTS or self.dead.isSet(at)) return null;
        var i = at + 1;
        while (i < self.body.len and isWord(self.body[i])) i += 1;
        const key = self.body[at + 1 .. i];
        var buf: [64]u8 = undefined;
        if (key.len > 0 and i < self.body.len and self.body[i] == '>') if (std.fmt.bufPrint(&buf, "</{s}>", .{key})) |close| {
            var j = i + 1;
            while (firstIn(self.body, j, self.body.len, &.{.{ .lit = close }})) |hit| : (j = hit.end) {
                if (self.atEnd(hit.end) or self.elementAt(hit.end, depth + 1) != null)
                    return .{ .key = key, .value = self.body[i + 1 .. hit.at], .end = hit.end };
            }
        } else |_| {};
        self.dead.set(at);
        return null;
    }
};

/// The first of `ends` with only elements between `from` and it.
pub fn findElementsEnd(allocator: std.mem.Allocator, text: []const u8, from: usize, ends: []const Tag) std.mem.Allocator.Error!?Hit {
    var i = from;
    while (firstIn(text, i, text.len, ends)) |hit| : (i = hit.end) {
        var elements = try Elements.init(allocator, text[from..hit.at]);
        defer elements.deinit(allocator);
        if (elements.next(0) != null) return hit;
    }
    return null;
}

fn callEnd(text: []const u8, from: usize, ends: []const Tag, c: Call) ?Hit {
    var i = from;
    while (firstIn(text, i, text.len, ends)) |hit| {
        const arg = firstIn(text, i, hit.at, c.arg) orelse return hit;
        const value = textEnd(text, arg.end, c.value_end, c.value) orelse
            return if (c.value.cdata and openCdata(text, arg.end)) null else hit;
        i = value.end;
    }
    return null;
}

// ── tests ──

fn expectBody(want: ?[]const u8, text: []const u8, ends: []const Tag, kind: Kind) !void {
    const hit = find(text, 0, ends, kind) orelse return testing.expectEqual(@as(?[]const u8, null), want);
    try testing.expectEqualStrings(want orelse return error.ExpectedNoEnd, text[0..hit.at]);
}

test "call_end: in JSON a marker inside a string does not count, unless the quotes do not pair" {
    const ends = [_]Tag{.{ .lit = "</t>" }};
    try expectBody("{\"a\":\"x </t> \\\" </t>\"}", "{\"a\":\"x </t> \\\" </t>\"}</t> {\"b\":\"</t>\"}", &ends, .json);
    try expectBody("{\"a\":1", "{\"a\":1</t>{\"b\":2}</t>", &ends, .json);
    // The string never ends, or ends before a letter.
    try expectBody("{\"a\":\"x}", "{\"a\":\"x}</t>{\"b\":2}</t>", &ends, .json);
    try expectBody("{\"a\":\"say \"hi\" ", "{\"a\":\"say \"hi\" </t> now\"}</t>", &ends, .json);
    try expectBody(null, "{\"a\":\"x\"}", &ends, .json);
}

test "call_end: many equal elements that never end are read in bounded time" {
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(testing.allocator);
    for (0..100) |_| try body.appendSlice(testing.allocator, "<a>x</a>");
    for (0..2000) |_| try body.appendSlice(testing.allocator, "<b>");
    for (0..2000) |_| try body.appendSlice(testing.allocator, "</b>");
    try body.appendSlice(testing.allocator, "junk");
    var elements = try Elements.init(testing.allocator, body.items);
    defer elements.deinit(testing.allocator);
    try testing.expectEqual(@as(?Elements.Element, null), elements.next(0));
}

test "call_end: in raw text the part behind a marker decides" {
    const ends = [_]Tag{.{ .lit = "</p>" }};
    var t: Text = .{
        .bound = &.{.{ .lit = "<p=" }},
        .call_end = &.{.{ .lit = "</f>" }},
        .after_call = &.{.{ .lit = "<f>" }},
    };
    try expectBody("a </p> b", "a </p> b</p></f>", &ends, .{ .text = t });
    // The text of the next argument is not a part of this one.
    try expectBody("a", "a</p>junk<p=b>y</p></f>", &ends, .{ .text = t });
    // An example call inside the value.
    try expectBody("<p=q>1</p></f>", "<p=q>1</p></f></p></f>", &ends, .{ .text = t });
    // Not closed: the next call keeps its argument.
    try expectBody(null, "a</f><f><p=b>y</p></f>", &ends, .{ .text = t });
    // Nothing fits.
    try expectBody("a ", "a </p> b </p> c", &ends, .{ .text = t });
    t.last = true;
    try expectBody("a </p> b ", "a </p> b </p> c", &ends, .{ .text = t });
}
