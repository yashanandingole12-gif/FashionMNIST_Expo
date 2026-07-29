import matplotlib.pyplot as plt
from torchvision import datasets, transforms

train_dataset = datasets.FashionMNIST( # ye bana object
    root="data",
    train=True,
    download=False,
    transform=transforms.ToTensor()
)
'''
image, label = train_dataset[450]
print(type(image)) #torch.Tensor
print(image.shape) # ([1,28,28])
print(train_dataset.classes[label])

# torch.Size([1,28,28]) 1 = channel, 28 = height, 28 = width
# now we are using BLACK & WHITE Image so we have 1 channel (1 color) for colour image it will be (R<G<B)
gray = image.squeeze()
# REMOVED THE CHANNEL USING THE SQUEEZE()
# squeez(): remove the extra dimension, it remove the dimension which size is 1

print(gray.shape)

plt.imshow(gray,cmap="gray")
plt.show() # pixel image!colour = gray

# INDXING
print(gray[10,15]) # row of zero
print(gray[0:,0])
print(gray.mean())
print(gray.min())
print(gray.max())
print(gray.sum())
# : means select al rows
# 0 means select the first column
'''


