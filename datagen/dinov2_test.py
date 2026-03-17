# from transformers import AutoImageProcessor, AutoModel
# from PIL import Image
# import requests
from transformers import Dinov2Backbone
import torch
import time
    

# processor = AutoImageProcessor.from_pretrained('/mnt/3d_shuyao/hug/models--facebook--dinov2-small/snapshots/ed25f3a31f01632728cabb09d1542f84ab7b0056/')
# model = AutoModel.from_pretrained('/mnt/3d_shuyao/hug/models--facebook--dinov2-small/snapshots/ed25f3a31f01632728cabb09d1542f84ab7b0056/', out_indices=[0,1,2,3])
# print('Model Init Success')
# url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
# image = Image.open(requests.get(url, stream=True).raw)


model = Dinov2Backbone.from_pretrained("/mnt/3d_shuyao/hug/models--facebook--dinov2-small/snapshots/ed25f3a31f01632728cabb09d1542f84ab7b0056/", out_indices=[0,1,2,3], out_features=["stage6", "stage12"])
# model = Dinov2Backbone.from_pretrained("facebook/dinov2-small", out_indices=[0,1,2,3])
device = torch.device('cuda')
model = model.to(device=device, dtype=torch.float16)

pixel_values = torch.randn(1, 3, 1280, 720).to(model.dtype).cuda()

start = time.time()
with torch.no_grad():
    outputs = model(pixel_values)
print(time.time() - start)
for feature_map in outputs.feature_maps:
    print(feature_map.shape)
    
# inputs = processor(images=image, return_tensors="pt")
# inputs['pixel_values'].to('cuda')
# print(inputs['pixel_values'].shape)
# outputs = model(**inputs)
# last_hidden_states = outputs.last_hidden_state
# print(outputs.keys())
# print(last_hidden_states.shape)
