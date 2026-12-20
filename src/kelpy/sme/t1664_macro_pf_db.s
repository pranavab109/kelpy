// ============================================================================
// t1664_macro_pf_db.s - DIRECT-B variant of t1664_macro_pf.s: B is read straight from the
// row-major matrix (row stride ldb bytes), no B packing.  Only the B addressing differs:
//   x1 advances by x17 (= ldb bytes) after every 64-float load instead of by 256 bytes, and
//   the per-strip B start advances by 256 bytes (64 columns) instead of K*256.
//   void t1664_macro_pf_db(Apack, B_rowmajor, C, K, ldc_bytes, mtiles, ntiles, zero, ldb_bytes)
//   (ldb_bytes is the 9th argument, passed on the stack).  Full 64-column strips only.
// Original header follows.
// t1664_macro_pf.s - 16x64 SME fp32 macro-kernel + C prefetch of the NEXT tile
//
// Same K loop and C load/store as t1664_1.s, but ONE smstart/smstop, ONE
// register save/restore and ONE ptrue setup for a whole block of tiles.
//
//   void t1664_macro_pf(const float* Apack, const float* Bpack, float* C,
//                    long K, long ldc_bytes, long mtiles, long ntiles,
//                    long zero);
//
//   x0 = packed A: mtiles panels, each K*16 floats  (panel i at +i*K*64 bytes)
//   x1 = packed B: ntiles panels, each K*64 floats  (panel j at +j*K*256 bytes)
//   x2 = C (top-left of the mtiles*16 x ntiles*64 block), row stride x4 bytes
//   x3 = K (any value >= 0)
//   x4 = ldc in bytes
//   x5 = mtiles (number of 16-row tiles), x6 = ntiles (number of 64-col tiles)
//   x7 = 0: C += A*B      nonzero: C = A*B (C is never read)
//
// Tile order: for each B panel j { for each A panel i { tile(i,j) } }
// so the 256*K-byte B panel stays hot while A panels stream.
// Only FULL tiles are handled here; edges are the caller's job.
//
// Difference to t1664_macro.s: at the start of each tile, the 16 rows x 4 cache lines of the NEXT
// tile's C are prefetched for store into L2 (prfm pstl2keep), so the next tile's ldr za / str za
// find their lines already on the way instead of paying a full memory latency each tile.
// ============================================================================
.global _t1664_macro_pf_db
.p2align 4

_t1664_macro_pf_db:
    cbz x5, Lm_early
    cbz x6, Lm_early
    ldr x17, [sp]               // 9th argument (on the stack): ldb in bytes

    sub sp, sp, #64
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]

    smstart

    ptrue p0.s
    ptrue pn8.s

    mov x11, x0                 // A base (restart point for each B panel)
    mov x13, x1                 // start of current B panel
    mov x15, x2                 // C top row of current 64-column strip
    mov x10, x2                 // C base of current tile
    mov x14, x5                 // A panels left in this strip

Lm_tile:
    mov x2, x10
    mov w12, #0
    cbz x7, Lm_loadc
    zero {za}
    b Lm_loaded

Lm_loadc:
.rept 16
    ldr za[w12, 0], [x2]
    ldr za[w12, 1], [x2, #1, mul vl]
    ldr za[w12, 2], [x2, #2, mul vl]
    ldr za[w12, 3], [x2, #3, mul vl]
    add x2, x2, x4
    add w12, w12, #4
.endr

Lm_loaded:
    mov x1, x13                 // B panel start (x0 already points at this A panel)

    // prefetch next tile's C (16 rows x 256 bytes)
    add x16, x10, x4, lsl #4    // next tile in this strip
    cmp x14, #1
    b.ne Lm_pf_go
    add x16, x15, #256          // last tile of the strip: first tile of the next strip
Lm_pf_go:
.rept 16
    prfm pstl2keep, [x16]
    prfm pstl2keep, [x16, #64]
    prfm pstl2keep, [x16, #128]
    prfm pstl2keep, [x16, #192]
    add x16, x16, x4
.endr

    lsr x8, x3, #3
    and x9, x3, #7
    cbz x8, Lm_ktail2
    sub x8, x8, #1

    ld1w {z0.s - z3.s}, pn8/z, [x0]
    addvl x0, x0, #4
    ld1w {z4.s - z7.s}, pn8/z, [x0]
    addvl x0, x0, #4

    ld1w {z8.s - z11.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)
    ld1w {z12.s - z15.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)
    ld1w {z16.s - z19.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)
    ld1w {z20.s - z23.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

.p2align 4
Lm_kloop:
    subs x8, x8, #1
    b.lt Lm_ktail1

    fmopa za0.s, p0/m, p0/m, z0.s, z8.s
    fmopa za1.s, p0/m, p0/m, z0.s, z9.s
    fmopa za2.s, p0/m, p0/m, z0.s, z10.s
    fmopa za3.s, p0/m, p0/m, z0.s, z11.s

    ld1w {z8.s - z11.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z1.s, z12.s
    fmopa za1.s, p0/m, p0/m, z1.s, z13.s
    fmopa za2.s, p0/m, p0/m, z1.s, z14.s
    fmopa za3.s, p0/m, p0/m, z1.s, z15.s

    ld1w {z12.s - z15.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z2.s, z16.s
    fmopa za1.s, p0/m, p0/m, z2.s, z17.s
    fmopa za2.s, p0/m, p0/m, z2.s, z18.s
    fmopa za3.s, p0/m, p0/m, z2.s, z19.s

    ld1w {z16.s - z19.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z3.s, z20.s
    fmopa za1.s, p0/m, p0/m, z3.s, z21.s
    fmopa za2.s, p0/m, p0/m, z3.s, z22.s
    fmopa za3.s, p0/m, p0/m, z3.s, z23.s

    ld1w {z20.s - z23.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    ld1w {z0.s - z3.s}, pn8/z, [x0]


    fmopa za0.s, p0/m, p0/m, z4.s, z8.s
    fmopa za1.s, p0/m, p0/m, z4.s, z9.s
    fmopa za2.s, p0/m, p0/m, z4.s, z10.s
    fmopa za3.s, p0/m, p0/m, z4.s, z11.s

    ld1w {z8.s - z11.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z5.s, z12.s
    fmopa za1.s, p0/m, p0/m, z5.s, z13.s
    fmopa za2.s, p0/m, p0/m, z5.s, z14.s
    fmopa za3.s, p0/m, p0/m, z5.s, z15.s

    ld1w {z12.s - z15.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z6.s, z16.s
    fmopa za1.s, p0/m, p0/m, z6.s, z17.s
    fmopa za2.s, p0/m, p0/m, z6.s, z18.s
    fmopa za3.s, p0/m, p0/m, z6.s, z19.s

    ld1w {z16.s - z19.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z7.s, z20.s
    fmopa za1.s, p0/m, p0/m, z7.s, z21.s
    fmopa za2.s, p0/m, p0/m, z7.s, z22.s
    fmopa za3.s, p0/m, p0/m, z7.s, z23.s

    ld1w {z20.s - z23.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    ld1w {z4.s - z7.s}, pn8/z, [x0, #4, mul vl]

    addvl x0, x0, #8

    b Lm_kloop

Lm_ktail1:
    fmopa za0.s, p0/m, p0/m, z0.s, z8.s
    fmopa za1.s, p0/m, p0/m, z0.s, z9.s
    fmopa za2.s, p0/m, p0/m, z0.s, z10.s
    fmopa za3.s, p0/m, p0/m, z0.s, z11.s

    ld1w {z8.s - z11.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z1.s, z12.s
    fmopa za1.s, p0/m, p0/m, z1.s, z13.s
    fmopa za2.s, p0/m, p0/m, z1.s, z14.s
    fmopa za3.s, p0/m, p0/m, z1.s, z15.s

    ld1w {z12.s - z15.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z2.s, z16.s
    fmopa za1.s, p0/m, p0/m, z2.s, z17.s
    fmopa za2.s, p0/m, p0/m, z2.s, z18.s
    fmopa za3.s, p0/m, p0/m, z2.s, z19.s

    ld1w {z16.s - z19.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z3.s, z20.s
    fmopa za1.s, p0/m, p0/m, z3.s, z21.s
    fmopa za2.s, p0/m, p0/m, z3.s, z22.s
    fmopa za3.s, p0/m, p0/m, z3.s, z23.s

    ld1w {z20.s - z23.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z4.s, z8.s
    fmopa za1.s, p0/m, p0/m, z4.s, z9.s
    fmopa za2.s, p0/m, p0/m, z4.s, z10.s
    fmopa za3.s, p0/m, p0/m, z4.s, z11.s

    fmopa za0.s, p0/m, p0/m, z5.s, z12.s
    fmopa za1.s, p0/m, p0/m, z5.s, z13.s
    fmopa za2.s, p0/m, p0/m, z5.s, z14.s
    fmopa za3.s, p0/m, p0/m, z5.s, z15.s

    fmopa za0.s, p0/m, p0/m, z6.s, z16.s
    fmopa za1.s, p0/m, p0/m, z6.s, z17.s
    fmopa za2.s, p0/m, p0/m, z6.s, z18.s
    fmopa za3.s, p0/m, p0/m, z6.s, z19.s

    fmopa za0.s, p0/m, p0/m, z7.s, z20.s
    fmopa za1.s, p0/m, p0/m, z7.s, z21.s
    fmopa za2.s, p0/m, p0/m, z7.s, z22.s
    fmopa za3.s, p0/m, p0/m, z7.s, z23.s

Lm_ktail2:
    subs x9, x9, #1
    b.lt Lm_storec

    ld1w {z0.s}, p0/z, [x0]
    addvl x0, x0, #1
    ld1w {z8.s - z11.s}, pn8/z, [x1]
    add x1, x1, x17            // next k row of B (row stride)

    fmopa za0.s, p0/m, p0/m, z0.s, z8.s
    fmopa za1.s, p0/m, p0/m, z0.s, z9.s
    fmopa za2.s, p0/m, p0/m, z0.s, z10.s
    fmopa za3.s, p0/m, p0/m, z0.s, z11.s

    b Lm_ktail2

Lm_storec:
    mov x2, x10
    mov w12, #0
.rept 16
    str za[w12, 0], [x2]
    str za[w12, 1], [x2, #1, mul vl]
    str za[w12, 2], [x2, #2, mul vl]
    str za[w12, 3], [x2, #3, mul vl]
    add x2, x2, x4
    add w12, w12, #4
.endr

    // ---- next tile --------------------------------------------------------
    // After the K loop x0 sits exactly at the next A panel (K*64 bytes consumed).
    add x10, x10, x4, lsl #4    // next 16 rows of C
    subs x14, x14, #1
    b.ne Lm_tile

    // finished one 64-column strip: restart A, advance to the next B panel
    mov x0, x11
    add x13, x13, #256          // next 64 columns of the row-major B
    add x15, x15, #256          // + 64 floats
    mov x10, x15
    mov x14, x5
    subs x6, x6, #1
    b.ne Lm_tile

    smstop

    ldp d8, d9, [sp], #16
    ldp d10, d11, [sp], #16
    ldp d12, d13, [sp], #16
    ldp d14, d15, [sp], #16

Lm_early:
    ret
