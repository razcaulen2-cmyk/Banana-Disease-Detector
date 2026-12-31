import 'dart:typed_data';

import 'package:banana_disease_detector/data/history_store.dart';
import 'package:banana_disease_detector/inference/offline_classifier.dart';
import 'package:banana_disease_detector/main.dart';
// ignore: deprecated_member_use
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets('home links to all MusaCares sections', (tester) async {
    await tester.pumpWidget(
      MyApp(
        classifier: _FakeClassifier(),
        historyRepository: _FakeHistoryRepository(),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.text('MusaCares'), findsOneWidget);
    expect(find.text('One Stop App for all Banana Farmers.'), findsOneWidget);
    expect(find.text('Check a leaf'), findsOneWidget);
    expect(find.byTooltip('Classification history'), findsNothing);
    expect(
      tester.widget<NavigationBar>(find.byType(NavigationBar)).selectedIndex,
      2,
    );

    await tester.tap(find.text('Classify').last);
    await tester.pumpAndSettle();
    expect(find.text('Check a banana leaf'), findsOneWidget);
    expect(find.text('Take photo'), findsOneWidget);
    expect(find.text('Upload photo'), findsOneWidget);
    expect(
      find.textContaining('The classifier works offline.'),
      findsOneWidget,
    );

    await tester.tap(find.text('Diseases').last);
    await tester.pumpAndSettle();
    expect(find.text('Diseases'), findsNWidgets(2));
    expect(find.text('Cordana'), findsOneWidget);
    expect(find.text('Sigatoka'), findsOneWidget);
    expect(find.text('Healthy'), findsNothing);

    await tester.tap(find.text('History').last);
    await tester.pumpAndSettle();
    expect(find.text('History'), findsNWidgets(2));
    expect(find.text('No checks yet'), findsOneWidget);

    await tester.tap(find.text('Map').last);
    await tester.pumpAndSettle();
    expect(find.textContaining('One-time GPS lookup only'), findsOneWidget);
    expect(find.textContaining('mapped checks'), findsOneWidget);
    expect(find.textContaining('Bagontapay'), findsOneWidget);
    expect(find.textContaining('Explore Cotabato while online'), findsOneWidget);
    expect(find.text('Load offline map'), findsOneWidget);
  });
}

class _FakeClassifier implements DiseaseClassifier {
  @override
  Future<void> initialize() async {}

  @override
  DiseasePrediction predict(List<double> features) => const DiseasePrediction(
    label: 'Healthy',
    confidence: 1,
    probabilities: {'Healthy': 1},
  );

  @override
  void dispose() {}
}

class _FakeHistoryRepository implements HistoryRepository {
  @override
  Future<List<HistoryEntry>> load() async => const [];

  @override
  Future<HistoryEntry> add({
    required String label,
    required double confidence,
    required Uint8List imageBytes,
    double? latitude,
    double? longitude,
  }) async => HistoryEntry(
    id: 'test',
    label: label,
    confidence: confidence,
    imagePath: '',
    createdAt: DateTime.utc(2026),
    latitude: latitude,
    longitude: longitude,
  );
}
