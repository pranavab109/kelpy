import kelpy

x = kelpy.Tensor([6, 2], list(range(12)), True)
x[2:6, 0:2][1:3, 0:2].sum().backward()
assert list(x.grads) == [0]*6 + [1]*4 + [0]*2