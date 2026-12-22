import kelpy

x = kelpy.Tensor((2, 3), [1, 2, 3, 4, 5, 6])
x.transpose(0, 1).set_item(1, 100.0)
print(x.data)