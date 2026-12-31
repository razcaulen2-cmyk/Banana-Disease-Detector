import 'package:banana_disease_detector/data/disease_catalog.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('guide covers diseases with photos and crop impact guidance', () {
    expect(diseaseCatalog.map((disease) => disease.label).toSet(), {
      'Cordana',
      'Moko',
      'Panama',
      'Pestalotiopsis',
      'Sigatoka',
    });
    for (final disease in diseaseCatalog) {
      expect(disease.summary, isNotEmpty);
      expect(disease.signs, isNotEmpty);
      expect(disease.impact, isNotEmpty);
      expect(disease.actions, isNotEmpty);
      expect(disease.imageAsset, startsWith('assets/diseases/'));
    }
  });

  test('class lookup ignores capitalization', () {
    expect(diseaseForLabel('pAnAmA')?.label, 'Panama');
    expect(diseaseForLabel('healthy')?.label, 'Healthy');
    expect(diseaseForLabel('not-a-model-class'), isNull);
  });
}
