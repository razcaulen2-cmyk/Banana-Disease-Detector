import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:onnxruntime/onnxruntime.dart';

abstract interface class DiseaseClassifier {
  Future<void> initialize();
  DiseasePrediction predict(List<double> features);
  void dispose();
}

class DiseasePrediction {
  const DiseasePrediction({
    required this.label,
    required this.confidence,
    required this.probabilities,
  });

  final String label;
  final double confidence;
  final Map<String, double> probabilities;
}

class OfflineClassifier implements DiseaseClassifier {
  OrtSession? _healthySession;
  OrtSession? _diseaseSession;
  OrtRunOptions? _runOptions;
  late List<String> _classNames;
  late int _healthyClassIndex;
  late List<int> _healthyClasses;
  late List<int> _diseaseClasses;
  late _Scaler _healthyScaler;
  late _Scaler _diseaseScaler;
  late String _healthyProbabilityOutput;
  late String _diseaseProbabilityOutput;
  bool _initialized = false;

  @override
  Future<void> initialize() async {
    if (_initialized) return;
    final manifestBytes = await rootBundle.load('assets/models/manifest.json');
    final manifest =
        jsonDecode(
              utf8.decode(
                manifestBytes.buffer.asUint8List(
                  manifestBytes.offsetInBytes,
                  manifestBytes.lengthInBytes,
                ),
              ),
            )
            as Map<String, dynamic>;
    if (manifest['feature_count'] != 296) {
      throw StateError(
        'The packaged model expects an unsupported feature count.',
      );
    }

    _classNames = (manifest['class_names'] as List<dynamic>).cast<String>();
    _healthyClassIndex = manifest['healthy_class_index'] as int;
    if (_classNames.length != 6 ||
        _healthyClassIndex < 0 ||
        _healthyClassIndex >= _classNames.length ||
        _classNames[_healthyClassIndex] != 'healthy') {
      throw StateError('The packaged class order is invalid.');
    }
    final stages = manifest['stages'] as Map<String, dynamic>;
    final healthyStage = stages['healthy_gate'] as Map<String, dynamic>;
    final diseaseStage = stages['disease'] as Map<String, dynamic>;
    _healthyClasses = (healthyStage['classes'] as List<dynamic>).cast<int>();
    _diseaseClasses = (diseaseStage['classes'] as List<dynamic>).cast<int>();
    _healthyProbabilityOutput = healthyStage['probability_output'] as String;
    _diseaseProbabilityOutput = diseaseStage['probability_output'] as String;
    _healthyScaler = await _loadScaler(healthyStage['scaler'] as String);
    _diseaseScaler = await _loadScaler(diseaseStage['scaler'] as String);

    final healthyModel = await _loadModel(healthyStage['model'] as String);
    final diseaseModel = await _loadModel(diseaseStage['model'] as String);
    OrtEnv.instance.ptr;
    final options = OrtSessionOptions()..setIntraOpNumThreads(1);
    try {
      _healthySession = OrtSession.fromBuffer(healthyModel, options);
      _diseaseSession = OrtSession.fromBuffer(diseaseModel, options);
    } catch (_) {
      _healthySession?.release();
      _diseaseSession?.release();
      _healthySession = null;
      _diseaseSession = null;
      rethrow;
    } finally {
      options.release();
    }
    _runOptions = OrtRunOptions();
    _initialized = true;
  }

  @override
  DiseasePrediction predict(List<double> features) {
    if (!_initialized || _healthySession == null || _diseaseSession == null) {
      throw StateError('The offline classifier has not been initialized.');
    }
    if (features.length != 296 || features.any((value) => !value.isFinite)) {
      throw ArgumentError.value(
        features.length,
        'features',
        'Expected 296 finite values.',
      );
    }

    final healthyProbabilities = _runStage(
      _healthySession!,
      _healthyScaler,
      _healthyClasses,
      _healthyProbabilityOutput,
      features,
    );
    final healthyClassPosition = _healthyClasses.indexOf(_healthyClassIndex);
    if (healthyClassPosition < 0) {
      throw StateError(
        'The healthy-gate model does not include the healthy class.',
      );
    }
    final healthyProbability = healthyProbabilities[healthyClassPosition];

    final diseaseProbabilities = _runStage(
      _diseaseSession!,
      _diseaseScaler,
      _diseaseClasses,
      _diseaseProbabilityOutput,
      features,
    );
    final combined = List<double>.filled(_classNames.length, 0);
    combined[_healthyClassIndex] = healthyProbability;
    final diseaseMass = 1 - healthyProbability;
    for (var index = 0; index < _diseaseClasses.length; index++) {
      final classIndex = _diseaseClasses[index];
      if (classIndex < 0 ||
          classIndex >= combined.length ||
          classIndex == _healthyClassIndex) {
        throw StateError('The disease model contains an invalid class index.');
      }
      combined[classIndex] = diseaseMass * diseaseProbabilities[index];
    }
    final total = combined.fold<double>(0, (sum, value) => sum + value);
    if (!total.isFinite || total <= 0) {
      throw StateError('The classifier produced invalid class probabilities.');
    }
    for (var index = 0; index < combined.length; index++) {
      combined[index] /= total;
    }

    final ranked = List<int>.generate(combined.length, (index) => index)
      ..sort((first, second) => combined[second].compareTo(combined[first]));
    final probabilityMap = <String, double>{
      for (final index in ranked)
        _displayClassName(_classNames[index]): combined[index],
    };
    final predictedIndex = ranked.first;
    return DiseasePrediction(
      label: _displayClassName(_classNames[predictedIndex]),
      confidence: combined[predictedIndex],
      probabilities: probabilityMap,
    );
  }

  List<double> _runStage(
    OrtSession session,
    _Scaler scaler,
    List<int> classIndices,
    String probabilityOutput,
    List<double> features,
  ) {
    final scaled = scaler.transform(features);
    final input = OrtValueTensor.createTensorWithDataList(
      Float32List.fromList(scaled),
      [1, scaled.length],
    );
    List<OrtValue?>? outputs;
    try {
      outputs = session.run(
        _runOptions!,
        {'features': input},
        [probabilityOutput],
      );
      if (outputs.isEmpty || outputs.first is! OrtValueTensor) {
        throw StateError('The ONNX model did not return class probabilities.');
      }
      final value = (outputs.first! as OrtValueTensor).value;
      if (value is! List || value.isEmpty || value.first is! List) {
        throw StateError(
          'The ONNX model returned probabilities in an unexpected shape.',
        );
      }
      final probabilities = (value.first as List)
          .map((item) => (item as num).toDouble())
          .toList(growable: false);
      if (probabilities.length != classIndices.length ||
          probabilities.any((item) => !item.isFinite || item < 0)) {
        throw StateError(
          'The ONNX model returned invalid class probabilities.',
        );
      }
      return probabilities;
    } finally {
      for (final output in outputs ?? const <OrtValue?>[]) {
        output?.release();
      }
      input.release();
    }
  }

  Future<Uint8List> _loadModel(String filename) async {
    final data = await rootBundle.load('assets/models/$filename');
    return data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
  }

  Future<_Scaler> _loadScaler(String filename) async {
    final data = await rootBundle.load('assets/models/$filename');
    final decoded =
        jsonDecode(
              utf8.decode(
                data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
              ),
            )
            as Map<String, dynamic>;
    return _Scaler(
      mean: (decoded['mean'] as List<dynamic>)
          .cast<num>()
          .map((v) => v.toDouble())
          .toList(),
      scale: (decoded['scale'] as List<dynamic>)
          .cast<num>()
          .map((v) => v.toDouble())
          .toList(),
      weights: (decoded['weights'] as List<dynamic>)
          .cast<num>()
          .map((v) => v.toDouble())
          .toList(),
    );
  }

  @override
  void dispose() {
    _runOptions?.release();
    _runOptions = null;
    _healthySession?.release();
    _healthySession = null;
    _diseaseSession?.release();
    _diseaseSession = null;
    _initialized = false;
  }
}

class _Scaler {
  const _Scaler({
    required this.mean,
    required this.scale,
    required this.weights,
  });

  final List<double> mean;
  final List<double> scale;
  final List<double> weights;

  List<double> transform(List<double> features) {
    if (mean.length != features.length ||
        scale.length != features.length ||
        weights.length != features.length) {
      throw StateError(
        'The packaged feature scaler does not match the model input.',
      );
    }
    return List<double>.generate(features.length, (index) {
      if (!scale[index].isFinite || scale[index] == 0) {
        throw StateError(
          'The packaged feature scaler contains an invalid scale.',
        );
      }
      return (features[index] - mean[index]) / scale[index] * weights[index];
    }, growable: false);
  }
}

String _displayClassName(String value) =>
    value.isEmpty ? value : '${value[0].toUpperCase()}${value.substring(1)}';
