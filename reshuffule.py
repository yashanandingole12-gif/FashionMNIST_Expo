import matplotlib.pyplot as plt
from day2 import train_dataset

class Transformation:
    def __init__(self):
        """ Shows the Menu Driven Program """
        print("""
        MENU:
        1. Show Original
        2. Show BInary Grid
        3. Flip Horizontal 
        4. Flip Vertical
        5. Shift Rows
        6. Shift Columns
        7. Random Shuffle
        8. Reset
        9. Exit
        """)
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

    def info(self):
        print(f"""
        __________________________________________________________
        Image Number: {self.img_num}
        Image Shape: {self.raw_data.shape}
        Image Datatype: {self.train.dtype}
        Training Data: {len(self.train)}
        Raw Data: {self.raw_data.dtype}
        __________________________________________________________
        """)
    def load_image(self):
        print()
