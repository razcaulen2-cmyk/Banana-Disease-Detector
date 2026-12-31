import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:path_provider/path_provider.dart';

class HistoryEntry {
  const HistoryEntry({
    required this.id,
    required this.label,
    required this.confidence,
    required this.imagePath,
    required this.createdAt,
    this.latitude,
    this.longitude,
  });

  final String id;
  final String label;
  final double confidence;
  final String imagePath;
  final DateTime createdAt;
  final double? latitude;
  final double? longitude;

  bool get hasLocation => latitude != null && longitude != null;

  Map<String, Object?> toJson() => {
    'id': id,
    'label': label,
    'confidence': confidence,
    'imagePath': imagePath,
    'createdAt': createdAt.toIso8601String(),
    'latitude': latitude,
    'longitude': longitude,
  };

  factory HistoryEntry.fromJson(Map<String, dynamic> json) => HistoryEntry(
    id: json['id'] as String,
    label: json['label'] as String,
    confidence: (json['confidence'] as num).toDouble(),
    imagePath: json['imagePath'] as String,
    createdAt: DateTime.parse(json['createdAt'] as String),
    latitude: (json['latitude'] as num?)?.toDouble(),
    longitude: (json['longitude'] as num?)?.toDouble(),
  );
}

abstract interface class HistoryRepository {
  Future<List<HistoryEntry>> load();

  Future<HistoryEntry> add({
    required String label,
    required double confidence,
    required Uint8List imageBytes,
    double? latitude,
    double? longitude,
  });
}

class LocalHistoryStore implements HistoryRepository {
  Future<Directory> _storageDirectory() async {
    final documents = await getApplicationDocumentsDirectory();
    final directory = Directory(
      '${documents.path}${Platform.pathSeparator}MusaCares',
    );
    await directory.create(recursive: true);
    return directory;
  }

  @override
  Future<List<HistoryEntry>> load() async {
    final directory = await _storageDirectory();
    final historyFile = File(
      '${directory.path}${Platform.pathSeparator}history.json',
    );
    if (!await historyFile.exists()) return const [];

    final decoded = jsonDecode(await historyFile.readAsString());
    if (decoded is! List) {
      throw const FormatException(
        'The local classification history is invalid.',
      );
    }
    return decoded
        .map((item) => HistoryEntry.fromJson(item as Map<String, dynamic>))
        .toList(growable: false);
  }

  @override
  Future<HistoryEntry> add({
    required String label,
    required double confidence,
    required Uint8List imageBytes,
    double? latitude,
    double? longitude,
  }) async {
    final directory = await _storageDirectory();
    final id = DateTime.now().microsecondsSinceEpoch.toString();
    final imageFile = File(
      '${directory.path}${Platform.pathSeparator}leaf-$id.img',
    );
    await imageFile.writeAsBytes(imageBytes, flush: true);

    final entry = HistoryEntry(
      id: id,
      label: label,
      confidence: confidence,
      imagePath: imageFile.path,
      createdAt: DateTime.now(),
      latitude: latitude,
      longitude: longitude,
    );
    final entries = await load();
    await File(
      '${directory.path}${Platform.pathSeparator}history.json',
    ).writeAsString(
      jsonEncode([entry, ...entries].map((item) => item.toJson()).toList()),
      flush: true,
    );
    return entry;
  }
}
