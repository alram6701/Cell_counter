import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


folder_path = 'cell images'

image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

for image_file in image_files:
    image_path = os.path.join(folder_path, image_file)
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


blur = cv2.GaussianBlur(gray, (11, 11), 0)

kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
# kernel = np.identity(3, dtype=np.uint8)
# kernel[(2,0)] = 1
# kernel[(0,2)] = 1

dilated = cv2.dilate(blur, kernel, iterations=4)

plt.imshow(dilated, cmap='gray')
plt.show()

# canny = cv2.Canny(dilated, 10, 65, 3)
canny = cv2.Canny(dilated, 30, 150, 3)
# plt.imshow(canny, cmap='gray')
# plt.show()

dilated_canny = cv2.dilate(canny, (1, 1), iterations=0)
# plt.imshow(dilated_canny, cmap='gray')
# plt.show()

(cnt, hierarchy) = cv2.findContours(
    dilated_canny.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)


def is_cell(c):
    area = cv2.contourArea(c)
    return area > 0


contours = list(filter(is_cell, cnt))

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
# cv2.drawContours(rgb, contours, -1, (255,0, 0), 2)

for c in cnt:
    M = cv2.moments(c)
    if M['m00'] == 0:
        continue
    cx = int(M['m10']/M['m00'])
    cy = int(M['m01']/M['m00'])
    cv2.circle(rgb,(cx, cy), 10, (0,0, 255),2)

    # (x,y),radius = cv2.minEnclosingCircle(c)
    # center = (int(x),int(y))
    # radius = int(radius)
    # cv2.circle(rgb,center,radius,(0,255,0),2)
    # x,y,w,h = cv2.boundingRect(c)
    # cv2.rectangle(rgb,(x,y),(x+w,y+h),(0,0,255),2)

plt.imshow(rgb)
plt.show()


# circles = cv2.HoughCircles(dilated.copy(), cv2.HOUGH_GRADIENT, 1, 10)

print(len(cnt))
print(len(contours))
print(f"Number of contours in {image_files}: {len(contours)}")


import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

folder_path = '/Users/abbyramsey/Documents/other/cell images'

class trainingandtesting(Dataset):
    def __init__(self,folder_path, annotations):
        self.image_paths = folder_path
        #self.annotations = annotations???BOUNDING BOXES AND COORDINATES manual 
       # self.transforms = transforms.Compose([transforms.ToTensor()])

    def __len__(self):
        return len(self.folder_path)

    def __analyzeimage__(self, idx):


        image_path = self.folder_path[idx]
        image = cv2.imread(folder_path)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        
        blur = cv2.GaussianBlur(gray, (11, 11), 0)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

        
        dilated = cv2.dilate(blur, kernel, iterations=4)
        canny = cv2.Canny(dilated, 30, 150, 3)
        dilated_canny = cv2.dilate(canny, (1, 1), iterations=0)
        
        (cnt, hierarchy) = cv2.findContours(
            dilated_canny.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)


        plt.imshow(dilated_canny, cmap='gray')
        plt.show()


        def is_cell(c):
            area = cv2.contourArea(c)
            return area > 0
        contours = list(filter(is_cell, cnt))
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)#grey
        for c in cnt:
            M = cv2.moments(c)
            if M['m00'] == 0:
                continue
            cx = int(M['m10']/M['m00'])
            cy = int(M['m01']/M['m00'])
            cv2.circle(rgb, (cx, cy), 10, (0, 0, 255), 2)


        image = self.transforms(rgb)

       # target = self.annotations[idx]###????
        return image, target

def create_object_detection_model(num_classes):
    model = fasterrcnn_resnet50_fpn(pretrained=True)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model

def train(model, dataloader, criterion, optimizer, num_epochs=10):
    model.train()
    for epoch in range(num_epochs):
        for images, targets in dataloader:
            optimizer.zero_grad()
            images = list(image for image in images)
           ## targets = [{k: v for k, v in t.items()} for t in targets]



#transformers

#ANNOTATIONS
#
