import tensorflow as tf 
from tensorflow.keras.preprocessing.image import ImageDataGenerator 
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten,Dense,Dropout 
from tensorflow.keras.preprocessing import image 
import matplotlib.pyplot as plt 
import numpy as np 
import zipfile 
import os 
 
import zipfile 
import os 
 
# Upload ZIP manually in Colab or use Google Drive path 
zip_path = "/content/skin_dataset.zip" 
extract_path = "/content/skin_dataset" 
 
with zipfile.ZipFile(zip_path, 'r') as zip_ref: 
    zip_ref.extractall(extract_path) 
 
print("Extracted folders:", os.listdir(extract_path)) 
 
from tensorflow.keras.preprocessing.image import ImageDataGenerator 
 
img_size = (224, 224) 
batch_size = 32 
 
datagen = ImageDataGenerator( 
    rescale=1./255, 
    validation_split=0.2, 
    rotation_range=20, 
    width_shift_range=0.1, 
    height_shift_range=0.1, 
    zoom_range=0.1, 
    horizontal_flip=True, 
    fill_mode='nearest' 
) 
 
train_data = datagen.flow_from_directory( 
    extract_path, 
    target_size=img_size, 
    batch_size=batch_size, 
    class_mode='categorical', 
    subset='training' 
) 
 
val_data = datagen.flow_from_directory( 
    extract_path, 
    target_size=img_size, 
    batch_size=batch_size, 
    class_mode='categorical', 
    subset='validation' 
) 
 
class_labels = list(train_data.class_indices.keys()) 
print("Class Labels:", class_labels) 
 
import tensorflow as tf 
from tensorflow.keras.applications import MobileNetV2 
from tensorflow.keras.models import Model 
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout 
 
base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet') 
base_model.trainable = False  # Freeze pretrained layers 
 
x = base_model.output 
x = GlobalAveragePooling2D()(x) 
x = Dense(128, activation='relu')(x) 
x = Dropout(0.5)(x) 
output = Dense(len(class_labels), activation='softmax')(x) 
 
model = Model(inputs=base_model.input, outputs=output) 
 
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy']) 
model.summary() 
 
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint 
 
callbacks = [ 
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True), 
    ModelCheckpoint("best_model.h5", save_best_only=True) 
] 
 
history = model.fit( 
    train_data, 
    validation_data=val_data, 
    epochs=10, 
    callbacks=callbacks 
) 
 
symptoms_dict = { 
    "Actinic Keratosis": """ 
    • Rough, scaly patches 
    • Pink or red color 
    • May feel itchy or burn 
    • Flaky or crusty texture 
    • Common on sun-exposed areas like face, ears, neck, chest, backs of hands, forearms, scalp, or 
lips 
    """, 
    "Basal Cell Carcinoma": """ 
    • Pearly bump or waxy appearance 
    • May bleed or ooze 
    • Raised edges, often with visible blood vessels 
    • Flat, pale or yellow area that resembles a scar 
    • Commonly found on the face, ears, neck, scalp, shoulders, and back 
    """, 
    "Dermatofibroma": """ 
    • Small, firm nodule that feels rubbery 
    • Brown or reddish color 
    • May have a dimple when pinched 
    • Usually painless but may be itchy or tender 
    • Often found on arms, legs, or torso 
    """, 
    "Melanoma": """ 
    • Asymmetrical mole 
    • Irregular, uneven borders 
    • Color varies across the mole (dark brown, black, or multicolored) 
    • Diameter larger than a pencil eraser 
    • May itch, bleed, or ulcerate 
    • New or changing mole on the skin 
    """, 
    "Nevus": """ 
    • Uniform color (brown or black) 
    • Symmetrical borders 
    • Typically harmless 
    • Stable in shape, size, and color 
    • May be flat or slightly raised 
    • Commonly present from birth or childhood 
    """, 
    "Pigmented Benign Keratosis": """ 
    • Wart-like lesion 
    • Brown or black color 
    • Raised, often with a flat surface 
    • Not harmful 
    • Can be found on face, chest, shoulders, or back 
    """, 
    "Seborrheic Keratosis": """ 
    • Appears as a round or oval lesion 
    • Waxy, stuck-on appearance 
    • Usually tan, brown, or black 
    • May be flat or raised 
    • Common in aging individuals, often appearing on the face, chest, shoulders, or back 
    """, 
    "Squamous Cell Carcinoma": """ 
    • Crusty or scaly patch 
    • Red or pink color 
    • May bleed or ulcerate 
    • Sun-exposed areas like ears, face, lips, mouth, and hands 
    • Often raised with a firm base 
    """, 
    "Vascular Lesion": """ 
    • Red or blue spot 
    • May enlarge over time 
    • Commonly appears as a birthmark or abnormal blood vessels 
    • Can cause pain, irritation, or bleeding if damaged 
    • Found on the skin, mucous membranes, or internal organs 
    """ 
} 
 
remedies_dict = { 
    "Actinic Keratosis": """ 
    • Topical treatment with 5-Fluorouracil (5-FU) or Imiquimod cream 
    • Cryotherapy (freezing) 
    • Laser therapy (CO2 or Er:YAG lasers) 
    • Surgical excision for thicker lesions 
    • Avoid sun exposure and use broad-spectrum sunscreen (SPF 30 or higher) 
    • Regular check-ups to monitor progression 
    Skin Care Products: 
    • Aveeno Daily Moisturizing Lotion (hydrating) 
    • Neutrogena Sheer Zinc Dry-Touch Sunscreen SPF 50 
    """, 
    "Basal Cell Carcinoma": """ 
    • Surgical removal (Excision) 
    • Mohs surgery (if in cosmetically sensitive areas) 
    • Cryotherapy (freezing abnormal cells) 
    • Radiation therapy (for non-surgical candidates) 
    • Topical treatment (e.g., imiquimod, ingenol mebutate) 
    • Avoid UV exposure with broad-spectrum sunscreen 
    Skin Care Products: 
    • La Roche-Posay Anthelios Melt-in Sunscreen Milk SPF 60 
    • Aquaphor Healing Ointment (post-surgical recovery) 
    """, 
    "Dermatofibroma": """ 
    • Usually no treatment needed 
    • Surgical excision (if bothersome or growing) 
    • Cryotherapy (freezing the lesion) 
    • Laser treatment (if excision is not preferred) 
    • Keep the area moisturized to prevent irritation 
    Skin Care Products: 
    • CeraVe Moisturizing Cream 
    • Eucerin Original Healing Cream 
    """, 
    "Melanoma": """ 
    • Immediate surgical excision 
    • Sentinel node biopsy to check for spread 
    • Chemotherapy, immunotherapy, or targeted therapy (for advanced stages) 
    • Radiotherapy (for melanoma that has spread to the brain or other areas) 
    • Regular self-checks and dermatologist appointments 
    Skin Care Products: 
    • EltaMD UV Clear Broad-Spectrum SPF 46 (for sensitive skin) 
    • Neutrogena Hydro Boost Water Gel SPF 50 
    """, 
    "Nevus": """ 
    • No treatment needed if it remains stable 
    • Monitor for changes in size, shape, or color 
    • Surgical removal if suspicious or cosmetically bothersome 
    • Regular dermatological check-ups 
    Skin Care Products: 
    • Vanicream Gentle Facial Cleanser 
    • Neutrogena Hydro Boost SPF 30 
    """, 
    "Pigmented Benign Keratosis": """ 
    • Cryotherapy (freeze the lesion) 
    • Laser therapy (CO2 or YAG laser) 
    • Excision for thicker lesions 
    • Regular monitoring for any changes 
    • No specific treatment required unless symptomatic 
    Skin Care Products: 
    • Neutrogena Rapid Wrinkle Repair Retinol Oil 
    • Eucerin Advanced Repair Cream 
    """, 
    "Seborrheic Keratosis": """ 
    • Cosmetic removal through cryotherapy, laser therapy, or curettage 
    • No medical treatment needed if asymptomatic 
    • Avoid scratching the lesion to prevent irritation or infection 
    • Gentle cleansing and moisturizing 
    Skin Care Products: 
    • Vanicream Moisturizing Cream 
    • La Roche-Posay Toleriane Hydrating Gentle Cleanser 
    """, 
    "Squamous Cell Carcinoma": """ 
    • Surgical excision (standard treatment) 
    • Mohs surgery (for areas with high cosmetic value) 
    • Radiation therapy (in specific cases) 
    • Chemotherapy or immunotherapy for advanced cases 
    • Regular dermatology follow-ups 
    Skin Care Products: 
    • EltaMD UV Clear Broad-Spectrum SPF 46 
    • CeraVe Hydrating Facial Cleanser 
    """, 
    "Vascular Lesion": """ 
    • Laser therapy (Pulsed Dye Laser) 
    • Sclerotherapy (for blood vessel lesions) 
    • Cryotherapy (in some cases) 
    • Surgical excision if necessary 
    • Monitor for growth or bleeding 
    Skin Care Products: 
    • Eucerin Redness Relief Night Creme 
    • Avene Antirougeurs Redness Relief Soothing Cream 
    """ 
} 
 
import matplotlib.pyplot as plt 
 
plt.plot(history.history['accuracy'], label='Train Accuracy') 
plt.plot(history.history['val_accuracy'], label='Validation Accuracy') 
plt.legend() 
plt.title("Model Accuracy") 
plt.xlabel("Epochs") 
plt.ylabel("Accuracy") 
plt.grid(True) 
plt.show() 
 
from tensorflow.keras.preprocessing import image 
import numpy as np 
 
def predict_image(img): 
    img = img.resize((224, 224)) 
    img_array = image.img_to_array(img) / 255.0 
    img_array = np.expand_dims(img_array, axis=0) 
 
    prediction = model.predict(img_array)[0] 
    top_idx = np.argmax(prediction) 
    disease = class_labels[top_idx] 
    confidence = prediction[top_idx] * 100 
 
    prediction_text = f"Prediction: {disease} ({confidence:.2f}%)" 
    symptoms = symptoms_dict.get(disease, "No symptoms found.") 
    remedies = remedies_dict.get(disease, "No remedies found.") 
    full_report = f"{prediction_text}\n\nSymptoms:\n{symptoms}\n\nRemedies:\n{remedies}" 
 
    return img, prediction_text, full_report 
 
!pip install gradio 
import gradio as gr 
 
gr.Interface( 
    fn=predict_image, 
    inputs=gr.Image(type="pil", label="Upload Skin Image"), 
    outputs=[ 
        gr.Image(label="Uploaded Image"), 
        gr.Textbox(label="Prediction", lines=2), 
        gr.Textbox(label="Symptoms & Remedies", lines=10) 
    ], 
    title="Skin Cancer Classifier with Remedies", 
    description="Upload a skin lesion image. Detect 9 types of skin conditions. Get symptoms and 
remedies instantly." 
).launch(share=True)