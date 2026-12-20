// Assembled only to find out whether the toolchain understands SME (see CMakeLists.txt).
    .text
    .globl _kelpy_sme_probe
_kelpy_sme_probe:
    smstart
    smstop
    ret
