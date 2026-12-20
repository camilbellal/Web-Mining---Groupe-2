import shutil, kagglehub
path = kagglehub.dataset_download("rush4ratio/video-game-sales-with-ratings")
shutil.copy(f"{path}/Video_Games_Sales_as_at_22_Dec_2016.csv", "data/")
print("Copié dans data/") 
