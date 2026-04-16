# Jag importerar de bibliotek jag behöver för att koden ska fungera
import boto3        # För att använda Amazon Rekognition
import os           # För att läsa filer från min dator
import pandas as pd # För att räkna och organisera data
import matplotlib.pyplot as plt  # För att rita diagram

# Här ansluter jag till Amazon Rekognition via AWS
client = boto3.client('rekognition', region_name='eu-west-1')

# Här anger jag var mina bilder finns på datorn
IMAGE_FOLDER = r'C:\Users\sameh\Desktop\AI IoT - Kunskapskontroll 1\rec_bilder'

# Jag skapar en tom lista där jag ska spara alla etiketter som Rekognition hittar
all_labels = []

# Nu går jag igenom varje bild i mappen en efter en
for filename in os.listdir(IMAGE_FOLDER):
    
    # Jag kollar så att filen verkligen är en bild
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        
        # Jag skapar hela sökvägen till bilden
        image_path = os.path.join(IMAGE_FOLDER, filename)
        
        # Jag öppnar och läser bilden
        with open(image_path, 'rb') as image_file:
            image_bytes = image_file.read()
        
        # Jag skickar bilden till Amazon Rekognition för analys
        # MaxLabels=5 betyder att jag max vill ha 5 etiketter per bild
        # MinConfidence=80 betyder att Rekognition måste vara 80% säker
        response = client.detect_labels(
            Image={'Bytes': image_bytes},
            MaxLabels=5,
            MinConfidence=80
        )
        
        # Jag sparar etiketterna som Rekognition hittade i min lista
        for label in response['Labels']:
            all_labels.append(label['Name'])
        
        # Jag skriver ut i terminalen så jag ser att det går framåt
        print(f'Analyserade bilden: {filename}')

# Jag räknar hur många gånger varje etikett dyker upp och tar topp 10
label_counts = pd.Series(all_labels).value_counts().head(10)

# Jag skapar ett cirkeldiagram över resultatet
plt.figure(figsize=(10, 7))
plt.pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%')
plt.title('Topp 10 vanligaste objekt i bilderna (Amazon Rekognition)')

# Jag sparar diagrammet som en bildfil
plt.savefig(r'C:\Users\sameh\Desktop\AI IoT - Kunskapskontroll 1\resultat.png')

# Jag visar diagrammet på skärmen
plt.show()

print('Klart! Diagrammet har sparats i din mapp.')