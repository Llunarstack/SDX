//! Streaming FNV-1a 64-bit over lines — fast "did this manifest change?" fingerprint.
const std = @import("std");

const FNV_OFFSET: u64 = 146959810393466560;
const FNV_PRIME: u64 = 1099511628211;

fn fnv1a64_update(h: u64, slice: []const u8) u64 {
    var x = h;
    for (slice) |b| {
        x ^= b;
        x *%= FNV_PRIME;
    }
    return x;
}

fn usage() void {
    std.debug.print(
        \\sdx-linecrc — FNV-1a 64 fingerprint of stdin or file (line-oriented, includes \\n)
        \\Usage:
        \\  sdx-linecrc --file PATH
        \\  cat manifest.jsonl | sdx-linecrc
        \\
    , .{});
}

fn hashFile(io: std.Io, file: std.Io.File, hash: *u64, line_count: *u64, byte_count: *u64) !void {
    var offset: u64 = 0;
    var buf: [65536]u8 = undefined;
    while (true) {
        const n = try file.readPositionalAll(io, &buf, offset);
        if (n == 0) break;
        byte_count.* += n;
        hash.* = fnv1a64_update(hash.*, buf[0..n]);
        for (buf[0..n]) |c| {
            if (c == '\n') line_count.* += 1;
        }
        offset += n;
        if (n < buf.len) break;
    }
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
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

    var hash: u64 = FNV_OFFSET;
    var line_count: u64 = 0;
    var byte_count: u64 = 0;

    if (file_path) |p| {
        const file = try std.Io.Dir.cwd().openFile(io, p, .{});
        defer file.close(io);
        try hashFile(io, file, &hash, &line_count, &byte_count);
    } else {
        try hashFile(io, std.Io.File.stdin(), &hash, &line_count, &byte_count);
    }

    var out_buf: [256]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &out_buf);
    try writer.interface.print("fnv1a64={x} lines={d} bytes={d}\n", .{ hash, line_count, byte_count });
    try writer.interface.flush();
}
