# MusaCares mobile app

MusaCares is an offline-first Flutter app for screening banana-leaf images with
the bundled two-stage ONNX classifier.

## App features

- **Home:** app branding and four simple shortcuts; Home is centered in the
  bottom navigation.
- **Classify:** take or select a photo; inference and preprocessing run on the
  phone. Model confidence is shown alongside the six class probabilities.
- **Diseases:** photo references, signs, possible crop impacts, and cautious
  next steps for Cordana, Moko, Panama, Pestalotiopsis, and Sigatoka. Healthy
  remains a valid model result but is not listed as a disease.
- **History:** stores each result, its photo, timestamp, and optional GPS
  coordinates in app-private storage on the phone.
- **Map:** plots only checks that were explicitly geotagged. GPS is requested
  only after the user chooses **Add location** following a classification, or
  when the user taps **My location**. Both actions request one current position;
  neither tracks the user in the background. GPS can work without internet,
  though a fix may take longer or fail if satellite reception is poor. An
  opted-in classification point is saved locally with its history record. The
  initial online map view is centered on M'lang, Bagontapay, and Tulunan in
  Cotabato.

The disease guide photos are representative local training-set samples and
remain available offline. They are visual references, not verified diagnoses.

The app does not upload the image, classification, or GPS data. Android removes
the app-private history when MusaCares is uninstalled.

## Offline maps

Classification, history, GPS lookup, and saved location markers work offline.
The default OpenStreetMap basemap loads tiles from the internet and is not
downloaded or cached by the app. For an entirely offline basemap:

1. Obtain a raster `.mbtiles` map for the needed farm/region from a provider
   whose license permits your use.
2. Keep the provider's required attribution with the map data.
3. In **Map**, choose **Load offline map** and select the MBTiles file. MusaCares
   copies it to private app storage, uses it locally, and displays the attribution
   recorded in that file's metadata when available.

The public OpenStreetMap tile server is not used to bulk-download tiles or build
offline packages. OSM attribution is displayed when its online tiles are used;
offline tile-source attribution must follow the selected map provider's terms.

## Important use note

This is an image-based screening aid, not a laboratory diagnosis. Model
confidence is not the same as measured real-world accuracy. Similar symptoms
can have different causes; consult a qualified agricultural extension worker or
plant-health authority before taking disease-control action.

## Build

From this directory, run:

```powershell
flutter pub get
flutter analyze
flutter test
flutter build apk --release
```

The Android application label is **MusaCares**. The existing Android
application ID is retained so builds remain compatible with earlier installs
of this app.
