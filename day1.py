import torch
from sympy import true, shape
from torchvision import datasets

train_dataset = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True
)
"""print(type(train_dataset))
print(type(train_dataset.data))
print(type(train_dataset.targets))
print(type(train_dataset.classes))
print(type(train_dataset.class_to_idx))
print(train_dataset.__dict__.keys()) # shows only the actual data stored inside that specific object

"<class 'torchvision.datasets.mnist.FashionMNIST'>"


#rint(type(train_dataset.data))
#print(train_dataset.data.shape)
#print(train_dataset.data.dtype)

""""""

img = train_dataset.data[0]
#print(img)
#print(img.shape)
#print(img.dtype)
#print(img.max())
#print(img.min())

"""  """
img1 = train_dataset.data[0]
img2 = train_dataset.data[1]

#print(img1.dtype)
#print(img2.dtype)
#print(img1.max())
#print(img2.max())
####################

#print(train_dataset.classes)

class Student:
    def __init__(self):
        self.name = "yash"
        self.age = 20

s=Student()
#print(f"Student name:\n{s.name}\nStudent age:\n{s.age}")

image, label = train_dataset[0]
"""
"""#print(type(image))
print(type(train_dataset.data[0]))

print(train_dataset.class_to_idx)
print(type(train_dataset.class_to_idx))

"""
print("="* 40)
print("DATASET EXPLORER")
print("="* 40)

print(f"Dataset type: {type(train_dataset)},\n"
      f"No. of Images: {len(train_dataset)},\n"
      f"No. of labels: {len(train_dataset.targets)},\n"
      f"Image Shape: {train_dataset.data.shape},\n"
      f"Data type: {train_dataset.data.dtype},\n"
      f"Min pixel: {train_dataset.data.min().item()},\n"
      f"Max pixel: {train_dataset.data.max().item()},\n"
      f"First label: {train_dataset.targets[0].item()},\n"
      f"First Class: {train_dataset.classes[train_dataset.targets[0]]}")
# sab se phele train_dataset.classes run hoga jo use karega label of class

#########3
"""
print(type(train_dataset.targets))
print(train_dataset.targets.shape)
print(train_dataset.targets.dtype)
"""
print(train_dataset.__dict__.keys())
#print(train_dataset.classes)
#print(type(train_dataset.classes))

image, label = train_dataset[150]
print(image, label)




