import matplotlib.pyplot as plt
from day2 import train_dataset  # Ensure day2.py exists and has train_dataset
import torch
class Fashion:
    def __init__(self,dataset):
        self.dataset = dataset
        # Header
        print("=" * 40)
        print("      FASHION MNIST EXPLORER      ")
        print("=" * 40)
        print(f"Dataset Type: {type(dataset)}\n"
              f"Training Image: {len(dataset)}\n"
              f"Training Label: {len(dataset.targets)}\n"
              f"Number of Classes: {len(dataset.classes)}\n")
        self.img_num = int(input("Enter Image Number (0-59999): "))
        while True:
            if 0 <= self.img_num <= 59999:
                break
            else:
                print("Invalid Image Number")
                self.img_num = int(input("Enter a number: "))
        raw_data = train_dataset.data[self.img_num]
        self.raw_data = raw_data
        train, label = train_dataset[self.img_num]
        self.train = train
        self.label = label

    def show_dataset_info(self):
        """Display dataset type and shape."""
        print("---  Dataset Info  ---")
        print(f"Image Number: {self.img_num}\n")
        # print(type(self.train)) # <class 'torch.Tensor'>
        print("Image Shape",self.raw_data.shape)
        print(f"Tensor Shape: {self.train.shape}") #torch.Size([1, 28, 28])
        print("Raw Data Type: ", self.raw_data.dtype)
        print("Tensor Datatype: ",self.train.dtype) #torch.float32
        print("Pixel Range (Raw): ", self.raw_data.min(), self.raw_data.max()) # 0 -255
        print("Pixel Range (Tensor): ",self.train.min(), self.train.max())  # tensor(0.) tensor(1.)
        # Use the stored dataset object, not the image tensor
        print(f"Label: {self.label}\n"
              f"Class Name: {self.dataset.classes[self.label]}\n")
        #print(type(self.raw_data))

    def show_img(self):
        """Display the image."""
        print("---  Image Display  ---")
        self.gray = self.train.squeeze()
        print(f"Image #{self.img_num}\n"
              f"Class : {self.dataset.classes[self.label]}")
        plt.imshow(self.gray, cmap="gray")
        plt.show() #show img

    def pixel_inspector(self):
        """Display the pixel range."""
        print("---  Pixel Inspector  ---")
        gray = self.gray.squeeze() # use to get eh self.gray generated in show_img
        while True:
            row = int(input("Row: "))
            col = int(input("Column: "))
            if 0 <= row <= 27 and 0 <= col <= 27:
                value = gray[row, col]
                print(f"\nPixel Position : ({row}, {col})")
                print(f"Pixel value    : {value:.4f}")
                if 0 <= value >= 0.44:
                    print(f"Brightness : Light\n")
                elif 0.45 <= value >= 0.7:
                    print(f"Brightness : Medium\n")
                else:
                    print(f"Brightness : Bright\n")
                break
            else:
                print("--- That pixel is outside the image. Please try again. ---")

    def pixel_statistics(self):
        """Display the Pixel Statistics."""
        print("---  Pixel Statistics  ---")
        print(f"Minimum Pixel: {self.gray.min()}\n"
              f"Maximum Pixel: {self.gray.max()}\n"
              f"Average Pixel: {self.gray.mean()}\n"
              f"Standard Deviation: {self.gray.std()}\n"
              f"Sum of Pixel: {self.gray.sum()}\n")

    def image_statistics(self):
        """Display the Image Statistics."""
        print("---  Image Statistics  ---")
        height = self.gray.shape[0]
        width = self.gray.shape[1]
        dimensions = self.gray.ndim
        total_pixels = height * width
        print(f"Height: {height}\n"
              f"Width: {width}\n"
              f"Dimensions: {dimensions}\n"
              f"Total Pixels: {total_pixels}\n")

    def image_matrix(self):
        """Display the Image Matrix."""
        print("---  Image Matrix  ---")
        ffr = self.gray[:5, :]
        for index, row in enumerate(ffr):
            print(f"Rows:{index} {row}\n")

    def show_classes(self):
        """Display the classes."""
        print("---  Classes  ---")
        for index, class_name in enumerate(self.dataset.classes):
            print(f"Class Name:{index} -- {class_name}\n")

    def transform_menu(self):
        original = self.train.squeeze().clone()  # keep original safe
        transformed = original.clone()

        while True:
            print("\n--- Image Transformer Menu ---")
            print("1. Show Original")
            print("2. Show Binary Grid")
            print("3. Flip Horizontal")
            print("4. Flip Vertical")
            print("5. Shift Rows")
            print("6. Shift Columns")
            print("7. Random Shuffle")
            print("8. Reset")
            print("9. Exit")

            choice = int(input("Enter choice: "))

            if choice == 1:
                transformed = original.clone()
            elif choice == 2:
                transformed = (transformed > 0.5).float()
            elif choice == 3:
                transformed = torch.flip(transformed, dims=[1])
            elif choice == 4:
                transformed = torch.flip(transformed, dims=[0])
            elif choice == 5:
                transformed = torch.roll(transformed, shifts=1, dims=0)
            elif choice == 6:
                transformed = torch.roll(transformed, shifts=1, dims=1)
            elif choice == 7:
                transformed = transformed[torch.randperm(28), :]
            elif choice == 8:
                transformed = original.clone()
            elif choice == 9:
                print("Exiting Transformer Menu...")
                break
            else:
                print("Invalid choice, try again.")
                continue

            plt.imshow(transformed, cmap="gray")
            plt.show()


# Example usage:
if __name__ == "__main__":
    fashion = Fashion(train_dataset)  # Pass your dataset
    while True:
        fashion.show_dataset_info()
        fashion.show_img()
        fashion.pixel_inspector()
        fashion.pixel_statistics()
        fashion.image_statistics()
        fashion.image_matrix()
        fashion.show_classes()
        fashion.transform_menu()

        retry = input("Do you want to inspect another image? (y/n): ").lower()
        if retry == "n":
            print("Dora you like clothes")
            break

        new_num = int(input("Enter New Image Number: "))
        # Update the state of the existing object
        fashion.img_num = new_num
        fashion.train, fashion.label = fashion.dataset[new_num]
        fashion.raw_data = fashion.dataset.data[new_num]

