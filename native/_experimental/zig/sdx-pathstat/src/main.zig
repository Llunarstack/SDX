//! One path per line → TAB columns: path, size_bytes, status (ok|missing|error)
//! Resolves relative paths against the current working directory.
const std = @import("std");

fn usage() void {
    std.debug.print(
        \\sdx-pathstat — stat files listed one path per line
        \\  sdx-pathstat --file paths.txt
        \\  type paths.txt | sdx-pathstat
        \\
    , .{});
}

fn trimLine(buf: []const u8) []const u8 {
    var start: usize = 0;
    var end: usize = buf.len;
    while (start < end and (buf[start] == ' ' or buf[start] == '\t' or buf[start] == '\r')) {
        start += 1;
    }
    while (end > start and (buf[end - 1] == ' ' or buf[end - 1] == '\t' or buf[end - 1] == '\r')) {
        end -= 1;
    }
    return buf[start..end];
}

fn statAndPrint(io: std.Io, writer: *std.Io.Writer, path: []const u8) !void {
    if (path.len == 0) return;
    const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch {
        try writer.print("{s}\t0\tmissing\n", .{path});
        return;
    };
    defer file.close(io);
    const st = try file.stat(io);
    try writer.print("{s}\t{d}\tok\n", .{ path, st.size });
}

fn processBytes(io: std.Io, writer: *std.Io.Writer, bytes: []const u8) !void {
    var start: usize = 0;
    var i: usize = 0;
    while (i <= bytes.len) : (i += 1) {
        if (i == bytes.len or bytes[i] == '\n') {
            const line = trimLine(bytes[start..i]);
            if (line.len != 0) {
                statAndPrint(io, writer, line) catch |e| {
                    try writer.print("{s}\t0\terror:{s}\n", .{ line, @errorName(e) });
                };
            }
            start = i + 1;
        }
    }
}

fn readAll(io: std.Io, file: std.Io.File, allocator: std.mem.Allocator) ![]u8 {
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(allocator);
    var offset: u64 = 0;
    var buf: [65536]u8 = undefined;
    while (true) {
        const n = try file.readPositionalAll(io, &buf, offset);
        if (n == 0) break;
        try list.appendSlice(allocator, buf[0..n]);
        offset += n;
        if (n < buf.len) break;
    }
    return list.toOwnedSlice(allocator);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = init.gpa;
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, init.gpa);
    defer args.deinit();
    _ = args.next();

    var file_path: ?[]const u8 = null;
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--file")) {
            file_path = args.next() orelse return error.MissingFile;
        } else if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            usage();
            return;
        }
    }

    var out_buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &out_buf);

    const bytes = if (file_path) |p| blk: {
        const file = try std.Io.Dir.cwd().openFile(io, p, .{});
        defer file.close(io);
        break :blk try readAll(io, file, allocator);
    } else try readAll(io, std.Io.File.stdin(), allocator);
    defer allocator.free(bytes);

    try processBytes(io, &writer.interface, bytes);
    try writer.interface.flush();
}
