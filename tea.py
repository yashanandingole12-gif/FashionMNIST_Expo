import torch

a = torch.tensor([[1,2,3,4,5,6],
                 [7,8,9,10,11,12]],dtype =torch.float32, requires_grad=True)
b = torch.tensor([[12,11,10,9,8,7],
                  [6,5,4,3,2,1]],dtype =torch.float32, requires_grad=True)

c = torch.tensor([[1,2,3],
                  [4,5,6],
                  [7,8,9],
                  [10,11,12],
                  [13,14,15],
                  [1,2,3]],dtype =torch.float32, requires_grad=True)
"""
y = a - b
print(f"Substraction:\n{y}")
x = a + b
print(f"Addition:\n{x}")
z = a * b
print(f"Multiplication:\n{z.detach()}")
i = a / b
print(f"Division:\n{i.detach()}")
j = a // b
print(f"Floor Division:\n{j.detach()}")
k = a % b
print(f"Modulo:\n{k.detach()}")
x = (a + b) * 2
print(f"chaining:\n{x}")
"""
f = b @ c
print(f.shape)
print(f.dtype)
print(f.min())
print(f.max())
#print(f"mul:\n{f.detach()}")

p = a @ c
print(p.shape)
print(p.min())
print(p.max())

mul =  f * p
print(f"answer:\n{mul}")
print(mul.shape)
print(mul.dtype)
print(mul.min())


