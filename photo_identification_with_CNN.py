from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix
import numpy as np
import pandas as pd

#1.Normal network tanımlaması:
classifier = Sequential()
# 1. convolution katmanı ve pooling
classifier.add(Conv2D(32, (3, 3), input_shape=(64, 64, 3), activation='relu'))  #input_shape= okudğumuz resimleri 64*64 verir 3 de renklerden
classifier.add(MaxPooling2D(pool_size=(2, 2)))

# 2. convolution katmanı ve pooling
classifier.add(Conv2D(32, (3, 3), activation='relu'))
classifier.add(MaxPooling2D(pool_size=(2, 2)))

# Flattening:
classifier.add(Flatten())

# YSA:
classifier.add(Dense(units=128, activation='relu'))   #giriş nöronu
classifier.add(Dense(units=1, activation='sigmoid'))  #output_dim=sigmoid çıktı

# CNN:  Modelin eğitim için hazır hale gelmesini sağlar
classifier.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])  # ysa daki gibi


#2veri hazırlığı:
# CNN ve resimler:
train_datagen = ImageDataGenerator(rescale=1. / 255,     # resim işleme ile alakalı filtreler
                                   shear_range=0.2,                     #ImageDataGenerator:Resim verilerini doğrudan diskten okur
                                   zoom_range=0.2,
                                   horizontal_flip=True)

test_datagen = ImageDataGenerator(rescale=1. / 255)

training_set = train_datagen.flow_from_directory('veriler/training_set',    # training dosyası alma
                                                 target_size=(64, 64),
                                                 batch_size=32,
                                                 class_mode='binary')

test_set = test_datagen.flow_from_directory('veriler/test_set',             # test dosyası alma
                                            target_size=(64, 64),
                                            batch_size=32,
                                            class_mode='binary')
#3. Model Eğitimi:
classifier.fit(training_set,
               steps_per_epoch=len(training_set),   # her epoch da kaç sample okunacak
               epochs=25,                   # epocb sayısı
               validation_data=test_set,     #Her epoch sonunda modelin performansının test verisinden doğrulanır
               validation_steps=len(test_set))      # sample sayısı

#4. Tahmin Yapma ve Değerlendirme:
test_set.reset()        #verilerin baştan okunmasını sağlar
pred = classifier.predict(test_set, verbose=1)  # her bir test set deki sonuçlar döndürülür
pred[pred > .5] = 1   # tek çıktı yaratmak için
pred[pred <= .5] = 0

print('prediction gecti')

test_labels = test_set.classes    #test verilerinin gerçek etiketlerini alır

print('test_labels')
print(test_labels)

dosyaisimleri = test_set.filenames
sonuc = pd.DataFrame()                              #Tahminleri ve gerçek etiketleri df e dönüştürür
sonuc['dosyaisimleri'] = dosyaisimleri
sonuc['tahminler'] = pred
sonuc['test'] = test_labels

cm = confusion_matrix(test_labels, pred)
print(cm)
#[[115  36]
# [ 39  13]]
