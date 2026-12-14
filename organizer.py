import os
import shutil
def Input():
    while(True):
        folder = input("Enter name of the folder: ")
        if os.path.isdir(folder):
            break
        else:
            print(f"Error: '{folder}' is not a valid directory.\nPlease enter correct directory")
    return folder
def organize(folder):
    files = os.listdir(folder)
    for element in files:
        path=os.path.join(folder, element)
        if(os.path.isfile(path)):
            name,ext=os.path.splitext(element)
            if os.path.abspath(path) == os.path.abspath(__file__):
                continue
            ext=ext.lower()
            if(ext==".pt" or ext==".pth"):
                sub="checkpoints"
            elif(ext==".csv"):
                sub="data"
            elif(ext==".log"):
                sub="logs"
            elif(ext==".py"):
                sub="scripts"
            else:
                sub="others"
            p=os.path.join(folder,sub)
            os.makedirs(p,exist_ok=True)
            dest=os.path.join(p,element)
            counter=1
            while os.path.exists(dest):
                dest = os.path.join(p,f"{name}_{counter}{ext}")
                counter+=1
            try:
                shutil.move(path,dest)
            except OSError as e:
                print(e)
folder=Input()
organize(folder)
