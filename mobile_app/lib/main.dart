import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:file_picker/file_picker.dart';
// ignore: deprecated_member_use
import 'package:flutter/material.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:flutter_map_mbtiles/flutter_map_mbtiles.dart';
import 'package:geolocator/geolocator.dart';
import 'package:image_picker/image_picker.dart';
import 'package:latlong2/latlong.dart';
import 'package:path_provider/path_provider.dart';

import 'data/disease_catalog.dart';
import 'data/history_store.dart';
import 'inference/feature_extractor.dart';
import 'inference/offline_classifier.dart';

const _green = Color(0xFF27AE60);
const _darkGreen = Color(0xFF1F8A4C);
const _softGreen = Color(0xFFDFF7E8);

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key, this.classifier, this.historyRepository});

  final DiseaseClassifier? classifier;
  final HistoryRepository? historyRepository;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'MusaCares',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme:
            ColorScheme.fromSeed(
              seedColor: _green,
              brightness: Brightness.light,
            ).copyWith(
              primary: _green,
              onPrimary: Colors.white,
              secondary: _darkGreen,
              surface: const Color(0xFFFCFDFC),
            ),
        scaffoldBackgroundColor: const Color(0xFFF6FAF7),
        useMaterial3: true,
        appBarTheme: const AppBarTheme(
          backgroundColor: Color(0xFFF6FAF7),
          foregroundColor: Color(0xFF1F2937),
          centerTitle: false,
          elevation: 0,
          scrolledUnderElevation: 0,
        ),
        filledButtonTheme: FilledButtonThemeData(
          style: FilledButton.styleFrom(
            backgroundColor: _green,
            foregroundColor: Colors.white,
            minimumSize: const Size(0, 52),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(16),
            ),
          ),
        ),
        cardTheme: CardThemeData(
          color: Colors.white,
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(20),
            side: const BorderSide(color: Color(0xFFE7EEE9)),
          ),
        ),
        navigationBarTheme: NavigationBarThemeData(
          backgroundColor: Colors.white,
          indicatorColor: _softGreen,
          labelTextStyle: WidgetStateProperty.resolveWith(
            (states) => TextStyle(
              color: states.contains(WidgetState.selected)
                  ? _darkGreen
                  : const Color(0xFF617168),
              fontWeight: states.contains(WidgetState.selected)
                  ? FontWeight.w700
                  : FontWeight.w500,
            ),
          ),
        ),
      ),
      home: DiseaseDetectorHome(
        classifier: classifier ?? OfflineClassifier(),
        historyRepository: historyRepository ?? LocalHistoryStore(),
      ),
    );
  }
}

class DiseaseDetectorHome extends StatefulWidget {
  const DiseaseDetectorHome({
    super.key,
    required this.classifier,
    required this.historyRepository,
  });

  final DiseaseClassifier classifier;
  final HistoryRepository historyRepository;

  @override
  State<DiseaseDetectorHome> createState() => _DiseaseDetectorHomeState();
}

class _DiseaseDetectorHomeState extends State<DiseaseDetectorHome> {
  final _pageStorageKey = const PageStorageKey<String>('musacares-pages');
  int _selectedIndex = 2;
  final Set<int> _visitedPages = {2};
  List<HistoryEntry> _history = const [];
  bool _historyLoaded = false;
  bool _modelReady = false;
  String? _modelError;
  String? _historyError;

  @override
  void initState() {
    super.initState();
    _initializeClassifier();
    _loadHistory();
  }

  Future<void> _initializeClassifier() async {
    try {
      await widget.classifier.initialize();
      if (mounted) setState(() => _modelReady = true);
    } catch (error, stackTrace) {
      debugPrint('Offline model initialization failed: $error\n$stackTrace');
      if (mounted) {
        setState(
          () => _modelError = 'The offline model could not be loaded: $error',
        );
      }
    }
  }

  Future<void> _loadHistory() async {
    try {
      final entries = await widget.historyRepository.load();
      if (mounted) {
        setState(() {
          _history = entries;
          _historyLoaded = true;
          _historyError = null;
        });
      }
    } catch (error, stackTrace) {
      debugPrint(
        'Local classification history could not be loaded: $error\n$stackTrace',
      );
      if (mounted) {
        setState(() {
          _historyLoaded = true;
          _historyError = 'Local history could not be opened: $error';
        });
      }
    }
  }

  Future<void> _saveClassification({
    required Uint8List imageBytes,
    required DiseasePrediction prediction,
    double? latitude,
    double? longitude,
  }) async {
    final entry = await widget.historyRepository.add(
      label: prediction.label,
      confidence: prediction.confidence,
      imageBytes: imageBytes,
      latitude: latitude,
      longitude: longitude,
    );
    if (!mounted) return;
    setState(() {
      _history = [entry, ..._history];
      _historyError = null;
    });
  }

  void _selectPage(int index) {
    setState(() {
      _selectedIndex = index;
      _visitedPages.add(index);
    });
  }

  @override
  void dispose() {
    widget.classifier.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final pages = <Widget>[
      _visitedPages.contains(0)
          ? _ClassifyPage(
              classifier: widget.classifier,
              modelReady: _modelReady,
              modelError: _modelError,
              historyReady: _historyLoaded && _historyError == null,
              historyError: _historyError,
              onSaveClassification: _saveClassification,
              onShowHistory: () => _selectPage(3),
            )
          : const SizedBox.shrink(),
      _visitedPages.contains(1)
          ? const _DiseasesPage()
          : const SizedBox.shrink(),
      _HomePage(onSelect: _selectPage, historyCount: _history.length),
      _visitedPages.contains(3)
          ? _HistoryPage(entries: _history, error: _historyError)
          : const SizedBox.shrink(),
      _visitedPages.contains(4)
          ? _MapPage(entries: _history)
          : const SizedBox.shrink(),
    ];

    return Scaffold(
      body: SafeArea(
        child: IndexedStack(
          index: _selectedIndex,
          key: _pageStorageKey,
          children: pages,
        ),
      ),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _selectedIndex,
        onDestinationSelected: _selectPage,
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.center_focus_weak_rounded),
            selectedIcon: Icon(Icons.center_focus_strong_rounded),
            label: 'Classify',
          ),
          NavigationDestination(
            icon: Icon(Icons.menu_book_outlined),
            selectedIcon: Icon(Icons.menu_book_rounded),
            label: 'Diseases',
          ),
          NavigationDestination(
            icon: Icon(Icons.home_outlined),
            selectedIcon: Icon(Icons.home_rounded),
            label: 'Home',
          ),
          NavigationDestination(
            icon: Icon(Icons.history_outlined),
            selectedIcon: Icon(Icons.history_rounded),
            label: 'History',
          ),
          NavigationDestination(
            icon: Icon(Icons.map_outlined),
            selectedIcon: Icon(Icons.map_rounded),
            label: 'Map',
          ),
        ],
      ),
    );
  }
}

class _HomePage extends StatelessWidget {
  const _HomePage({required this.onSelect, required this.historyCount});

  final ValueChanged<int> onSelect;
  final int historyCount;

  @override
  Widget build(BuildContext context) {
    final textTheme = Theme.of(context).textTheme;
    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 16, 20, 24),
      children: [
        Container(
          padding: const EdgeInsets.fromLTRB(20, 22, 20, 24),
          decoration: BoxDecoration(
            gradient: const LinearGradient(
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
              colors: [Color(0xFF1F9D55), _green, Color(0xFF32C471)],
            ),
            borderRadius: BorderRadius.circular(28),
          ),
          child: Column(
            children: [
              const _BrandMark(size: 112),
              const SizedBox(height: 12),
              Text(
                'MusaCares',
                textAlign: TextAlign.center,
                style: textTheme.headlineMedium?.copyWith(
                  color: Colors.white,
                  fontWeight: FontWeight.w800,
                  letterSpacing: -0.5,
                ),
              ),
              const SizedBox(height: 6),
              Text(
                'One Stop App for all Banana Farmers.',
                textAlign: TextAlign.center,
                style: textTheme.bodyLarge?.copyWith(
                  color: Colors.white.withValues(alpha: 0.94),
                  fontWeight: FontWeight.w500,
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 24),
        Text(
          'Explore',
          style: textTheme.titleLarge?.copyWith(
            color: const Color(0xFF183D28),
            fontWeight: FontWeight.w800,
          ),
        ),
        const SizedBox(height: 12),
        GridView.count(
          crossAxisCount: 2,
          crossAxisSpacing: 12,
          mainAxisSpacing: 12,
          childAspectRatio: 1.28,
          shrinkWrap: true,
          physics: const NeverScrollableScrollPhysics(),
          children: [
            _HomeFeatureCard(
              icon: Icons.center_focus_strong_rounded,
              title: 'Classify',
              detail: 'Check a leaf',
              onTap: () => onSelect(0),
            ),
            _HomeFeatureCard(
              icon: Icons.menu_book_rounded,
              title: 'Diseases',
              detail: 'View the guide',
              onTap: () => onSelect(1),
            ),
            _HomeFeatureCard(
              icon: Icons.history_rounded,
              title: 'History',
              detail: '$historyCount saved',
              onTap: () => onSelect(3),
            ),
            _HomeFeatureCard(
              icon: Icons.map_rounded,
              title: 'Map',
              detail: 'View mapped checks',
              onTap: () => onSelect(4),
            ),
          ],
        ),
        const SizedBox(height: 16),
        const _NoticeCard(
          icon: Icons.info_outline_rounded,
          color: _softGreen,
          message:
              'Use screening as a guide. Confirm suspected disease with a local agricultural specialist.',
        ),
      ],
    );
  }
}

class _HomeFeatureCard extends StatelessWidget {
  const _HomeFeatureCard({
    required this.icon,
    required this.title,
    required this.detail,
    required this.onTap,
  });

  final IconData icon;
  final String title;
  final String detail;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Card(
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(20),
        child: Padding(
          padding: const EdgeInsets.all(14),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(icon, size: 34, color: _darkGreen),
              const SizedBox(height: 9),
              Text(
                title,
                textAlign: TextAlign.center,
                style: Theme.of(context).textTheme.titleMedium?.copyWith(
                  color: const Color(0xFF20352A),
                  fontWeight: FontWeight.w700,
                ),
              ),
              const SizedBox(height: 3),
              Text(
                detail,
                textAlign: TextAlign.center,
                style: Theme.of(
                  context,
                ).textTheme.bodySmall?.copyWith(color: const Color(0xFF66756C)),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _ClassifyPage extends StatefulWidget {
  const _ClassifyPage({
    required this.classifier,
    required this.modelReady,
    required this.modelError,
    required this.historyReady,
    required this.historyError,
    required this.onSaveClassification,
    required this.onShowHistory,
  });

  final DiseaseClassifier classifier;
  final bool modelReady;
  final String? modelError;
  final bool historyReady;
  final String? historyError;
  final Future<void> Function({
    required Uint8List imageBytes,
    required DiseasePrediction prediction,
    double? latitude,
    double? longitude,
  })
  onSaveClassification;
  final VoidCallback onShowHistory;

  @override
  State<_ClassifyPage> createState() => _ClassifyPageState();
}

class _ClassifyPageState extends State<_ClassifyPage> {
  final _imagePicker = ImagePicker();
  Uint8List? _imageBytes;
  DiseasePrediction? _prediction;
  bool _isBusy = false;
  String? _error;
  String? _notice;

  Future<void> _pickAndAnalyze(ImageSource source) async {
    if (!widget.modelReady || !widget.historyReady || _isBusy) {
      return;
    }
    setState(() {
      _isBusy = true;
      _error = null;
      _notice = null;
      _prediction = null;
    });
    try {
      final pickedImage = await _imagePicker.pickImage(source: source);
      if (pickedImage == null) {
        if (mounted) setState(() => _isBusy = false);
        return;
      }
      final imageBytes = await pickedImage.readAsBytes();
      if (mounted) setState(() => _imageBytes = imageBytes);
      final extraction = await extractMobileFeatures(imageBytes);
      final prediction = widget.classifier.predict(extraction.features);
      if (mounted) {
        setState(() => _prediction = prediction);
      }

      double? latitude;
      double? longitude;
      final addLocation = mounted ? await _askToAddLocation(context) : false;
      if (addLocation) {
        if (mounted) {
          setState(() => _notice = 'Getting a one-time GPS location…');
        }
        try {
          final position = await _getCurrentPosition();
          latitude = position.latitude;
          longitude = position.longitude;
        } catch (error, stackTrace) {
          debugPrint('Could not attach device location: $error\n$stackTrace');
          if (mounted) {
            setState(() {
              _notice = 'The result was saved without a location: $error';
            });
          }
        }
      }
      try {
        await widget.onSaveClassification(
          imageBytes: imageBytes,
          prediction: prediction,
          latitude: latitude,
          longitude: longitude,
        );
        if (mounted && latitude != null) {
          setState(
            () => _notice =
                'Saved with a one-time GPS location to local history.',
          );
        }
      } catch (error, stackTrace) {
        debugPrint(
          'Classification result could not be saved: $error\n$stackTrace',
        );
        if (mounted) {
          setState(
            () =>
                _error = 'Prediction is ready, but could not be saved: $error',
          );
        }
      }
    } catch (error, stackTrace) {
      debugPrint('Offline image analysis failed: $error\n$stackTrace');
      if (mounted) setState(() => _error = error.toString());
    } finally {
      if (mounted) setState(() => _isBusy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 8, 20, 28),
      children: [
        _PageHeading(
          title: 'Check a banana leaf',
          subtitle: 'Choose a clear photo. Analysis happens on this phone.',
          trailing: IconButton.filledTonal(
            tooltip: 'Classification history',
            onPressed: widget.onShowHistory,
            icon: const Icon(Icons.history_rounded),
          ),
        ),
        const SizedBox(height: 18),
        _ImagePreview(imageBytes: _imageBytes),
        const SizedBox(height: 14),
        Row(
          children: [
            Expanded(
              child: FilledButton.icon(
                onPressed: widget.modelReady && widget.historyReady && !_isBusy
                    ? () => _pickAndAnalyze(ImageSource.camera)
                    : null,
                icon: const Icon(Icons.camera_alt_outlined),
                label: const Text('Take photo'),
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: OutlinedButton.icon(
                onPressed: widget.modelReady && widget.historyReady && !_isBusy
                    ? () => _pickAndAnalyze(ImageSource.gallery)
                    : null,
                icon: const Icon(Icons.photo_library_outlined),
                label: const Text('Upload photo'),
                style: OutlinedButton.styleFrom(
                  minimumSize: const Size(0, 52),
                  foregroundColor: _darkGreen,
                  side: const BorderSide(color: _green),
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(16),
                  ),
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 14),
        const _NoticeCard(
          icon: Icons.location_on_outlined,
          color: _softGreen,
          message:
              'After each result, you can choose whether to save a one-time GPS location with it.',
        ),
        if (!widget.modelReady && widget.modelError == null) ...[
          const SizedBox(height: 12),
          const Center(child: CircularProgressIndicator()),
          const SizedBox(height: 8),
          const Center(child: Text('Preparing the offline model…')),
        ],
        if (!widget.historyReady &&
            widget.modelError == null &&
            widget.historyError == null)
          const _NoticeCard(
            icon: Icons.hourglass_top_rounded,
            color: Color(0xFFFFF3DF),
            message: 'Preparing secure local history storage…',
          ),
        if (widget.historyError case final error?)
          _NoticeCard(
            icon: Icons.error_outline,
            color: Theme.of(context).colorScheme.errorContainer,
            message: error,
          ),
        if (widget.modelError case final error?)
          _NoticeCard(
            icon: Icons.error_outline,
            color: Theme.of(context).colorScheme.errorContainer,
            message: error,
          ),
        if (_isBusy) ...[
          const SizedBox(height: 18),
          const LinearProgressIndicator(),
          const SizedBox(height: 8),
          const Text(
            'Analyzing on this phone. Older devices may take a little longer.',
            textAlign: TextAlign.center,
          ),
        ],
        if (_error case final error?)
          _NoticeCard(
            icon: Icons.info_outline,
            color: Theme.of(context).colorScheme.errorContainer,
            message: error,
          ),
        if (_notice case final notice?)
          _NoticeCard(
            icon: Icons.info_outline,
            color: const Color(0xFFFFF3DF),
            message: notice,
          ),
        if (_prediction case final prediction?) ...[
          const SizedBox(height: 10),
          _PredictionCard(prediction: prediction),
        ],
        const SizedBox(height: 16),
        const _NoticeCard(
          icon: Icons.wifi_off_rounded,
          color: _softGreen,
          message:
              'The classifier works offline. Photos, predictions, and any GPS tag stay on this phone.',
        ),
        const SizedBox(height: 10),
        Text(
          'The confidence score is not a measure of guaranteed accuracy. Confirm suspected disease with an agricultural specialist.',
          style: theme.textTheme.bodySmall?.copyWith(color: Colors.black54),
          textAlign: TextAlign.center,
        ),
      ],
    );
  }
}

Future<bool> _askToAddLocation(BuildContext context) async {
  final addLocation = await showDialog<bool>(
    context: context,
    builder: (context) => AlertDialog(
      icon: const Icon(Icons.location_on_outlined, color: _darkGreen),
      title: const Text('Add this result to the map?'),
      content: const Text(
        'MusaCares can save a one-time GPS location with this check. '
        'It does not track you in the background. GPS can work without internet, '
        'but a fix may take longer or fail when satellite reception is poor.',
      ),
      actions: [
        TextButton(
          onPressed: () => Navigator.pop(context, false),
          child: const Text('Not now'),
        ),
        FilledButton(
          onPressed: () => Navigator.pop(context, true),
          child: const Text('Add location'),
        ),
      ],
    ),
  );
  return addLocation ?? false;
}

class _ImagePreview extends StatelessWidget {
  const _ImagePreview({required this.imageBytes});

  final Uint8List? imageBytes;

  @override
  Widget build(BuildContext context) {
    return Container(
      height: 238,
      width: double.infinity,
      decoration: BoxDecoration(
        color: const Color(0xFFEAF1EC),
        borderRadius: BorderRadius.circular(22),
      ),
      clipBehavior: Clip.antiAlias,
      child: imageBytes == null
          ? Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                const Icon(Icons.eco_outlined, size: 52, color: _darkGreen),
                const SizedBox(height: 8),
                Text(
                  'Your leaf photo appears here',
                  style: TextStyle(color: Colors.grey[700]),
                ),
              ],
            )
          : Image.memory(imageBytes!, fit: BoxFit.contain),
    );
  }
}

class _PredictionCard extends StatelessWidget {
  const _PredictionCard({required this.prediction});

  final DiseasePrediction prediction;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final disease = diseaseForLabel(prediction.label);
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Icon(Icons.task_alt_rounded, color: _darkGreen),
                const SizedBox(width: 8),
                Text('Screening result', style: theme.textTheme.titleMedium),
              ],
            ),
            const SizedBox(height: 14),
            Text(
              prediction.label,
              style: theme.textTheme.headlineSmall?.copyWith(
                color: const Color(0xFF183D28),
                fontWeight: FontWeight.w800,
              ),
            ),
            const SizedBox(height: 4),
            Text(
              'Model confidence · ${(prediction.confidence * 100).toStringAsFixed(1)}%',
              style: theme.textTheme.bodyMedium?.copyWith(
                color: Colors.black54,
              ),
            ),
            if (disease != null) ...[
              const SizedBox(height: 12),
              Text(disease.summary, style: theme.textTheme.bodyMedium),
            ],
            const SizedBox(height: 14),
            for (final entry in prediction.probabilities.entries) ...[
              Row(
                children: [
                  Expanded(child: Text(entry.key)),
                  Text('${(entry.value * 100).toStringAsFixed(1)}%'),
                ],
              ),
              const SizedBox(height: 5),
              LinearProgressIndicator(
                value: entry.value.clamp(0, 1),
                borderRadius: BorderRadius.circular(5),
                minHeight: 6,
              ),
              const SizedBox(height: 10),
            ],
          ],
        ),
      ),
    );
  }
}

class _DiseasesPage extends StatelessWidget {
  const _DiseasesPage();

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 8, 20, 28),
      children: [
        const _PageHeading(
          title: 'Diseases',
          subtitle:
              'Recognize common signs and possible crop impacts. A photo cannot confirm a diagnosis.',
        ),
        const SizedBox(height: 18),
        for (final disease in diseaseCatalog)
          Padding(
            padding: const EdgeInsets.only(bottom: 12),
            child: _DiseaseCard(disease: disease),
          ),
      ],
    );
  }
}

class _DiseaseCard extends StatelessWidget {
  const _DiseaseCard({required this.disease});

  final DiseaseInfo disease;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Card(
      child: ExpansionTile(
        tilePadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 6),
        childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
        leading: Container(
          height: 64,
          width: 64,
          clipBehavior: Clip.antiAlias,
          decoration: BoxDecoration(borderRadius: BorderRadius.circular(14)),
          child: Image.asset(
            disease.imageAsset,
            fit: BoxFit.cover,
            errorBuilder: (context, error, stackTrace) => const ColoredBox(
              color: _softGreen,
              child: Icon(
                Icons.image_not_supported_outlined,
                color: _darkGreen,
              ),
            ),
          ),
        ),
        title: Text(
          disease.label,
          style: theme.textTheme.titleMedium?.copyWith(
            color: const Color(0xFF20352A),
            fontWeight: FontWeight.w700,
          ),
        ),
        subtitle: Text(disease.pathogen),
        children: [
          ClipRRect(
            borderRadius: BorderRadius.circular(16),
            child: Image.asset(
              disease.imageAsset,
              width: double.infinity,
              height: 190,
              fit: BoxFit.cover,
            ),
          ),
          const SizedBox(height: 6),
          Text(
            'Representative training-set photo · visual reference only',
            style: theme.textTheme.bodySmall?.copyWith(color: Colors.black54),
          ),
          const SizedBox(height: 14),
          Align(
            alignment: Alignment.centerLeft,
            child: Text(disease.summary, style: theme.textTheme.bodyMedium),
          ),
          const SizedBox(height: 14),
          _BulletSection(title: 'Cause', items: [disease.pathogen]),
          const SizedBox(height: 10),
          _BulletSection(title: 'Signs to watch for', items: disease.signs),
          const SizedBox(height: 10),
          _BulletSection(
            title: 'Possible crop impact',
            items: [disease.impact],
          ),
          const SizedBox(height: 10),
          _BulletSection(title: 'Practical next steps', items: disease.actions),
        ],
      ),
    );
  }
}

class _BulletSection extends StatelessWidget {
  const _BulletSection({required this.title, required this.items});

  final String title;
  final List<String> items;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          title,
          style: Theme.of(context).textTheme.titleSmall?.copyWith(
            color: _darkGreen,
            fontWeight: FontWeight.w700,
          ),
        ),
        const SizedBox(height: 4),
        for (final item in items)
          Padding(
            padding: const EdgeInsets.only(top: 5),
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('•  '),
                Expanded(child: Text(item)),
              ],
            ),
          ),
      ],
    );
  }
}

class _HistoryPage extends StatelessWidget {
  const _HistoryPage({required this.entries, this.error});

  final List<HistoryEntry> entries;
  final String? error;

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 8, 20, 28),
      children: [
        const _PageHeading(
          title: 'History',
          subtitle: 'Your saved classifications and photos stay on this phone.',
        ),
        const SizedBox(height: 14),
        if (error != null)
          _NoticeCard(
            icon: Icons.error_outline,
            color: Theme.of(context).colorScheme.errorContainer,
            message: error!,
          )
        else if (entries.isEmpty)
          const SizedBox(
            height: 300,
            child: _EmptyState(
              icon: Icons.history_rounded,
              title: 'No checks yet',
              message:
                  'Your classifications and photos will appear here after your first check.',
            ),
          )
        else ...[
          Text(
            '${entries.length} ${entries.length == 1 ? 'saved check' : 'saved checks'}',
            style: Theme.of(
              context,
            ).textTheme.bodyMedium?.copyWith(color: const Color(0xFF617168)),
          ),
          const SizedBox(height: 10),
          for (final entry in entries)
            Padding(
              padding: const EdgeInsets.only(bottom: 10),
              child: _HistoryTile(entry: entry),
            ),
        ],
      ],
    );
  }
}

class _HistoryTile extends StatelessWidget {
  const _HistoryTile({required this.entry});

  final HistoryEntry entry;

  @override
  Widget build(BuildContext context) {
    return Card(
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: () => _showHistoryDetails(context, entry),
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Row(
            children: [
              ClipRRect(
                borderRadius: BorderRadius.circular(14),
                child: SizedBox(
                  width: 68,
                  height: 68,
                  child: Image.file(
                    File(entry.imagePath),
                    fit: BoxFit.cover,
                    errorBuilder: (context, error, stackTrace) =>
                        const ColoredBox(
                          color: Color(0xFFEAF1EC),
                          child: Icon(Icons.eco_outlined, color: _darkGreen),
                        ),
                  ),
                ),
              ),
              const SizedBox(width: 13),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      entry.label,
                      style: Theme.of(context).textTheme.titleMedium?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    const SizedBox(height: 3),
                    Text(
                      '${(entry.confidence * 100).toStringAsFixed(1)}% confidence',
                      style: Theme.of(context).textTheme.bodySmall,
                    ),
                    const SizedBox(height: 3),
                    Text(
                      _formatDate(entry.createdAt),
                      style: Theme.of(
                        context,
                      ).textTheme.bodySmall?.copyWith(color: Colors.black54),
                    ),
                  ],
                ),
              ),
              if (entry.hasLocation)
                const Padding(
                  padding: EdgeInsets.only(right: 6),
                  child: Icon(Icons.location_on, color: _darkGreen, size: 20),
                ),
              const Icon(Icons.chevron_right_rounded),
            ],
          ),
        ),
      ),
    );
  }
}

Future<void> _showHistoryDetails(
  BuildContext context,
  HistoryEntry entry,
) async {
  await showModalBottomSheet<void>(
    context: context,
    isScrollControlled: true,
    showDragHandle: true,
    builder: (context) => SafeArea(
      child: SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(20, 4, 20, 30),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(18),
              child: Image.file(
                File(entry.imagePath),
                width: double.infinity,
                height: 260,
                fit: BoxFit.contain,
                errorBuilder: (context, error, stackTrace) => const SizedBox(
                  height: 180,
                  child: Center(child: Text('The saved photo is unavailable.')),
                ),
              ),
            ),
            const SizedBox(height: 16),
            Text(
              entry.label,
              style: Theme.of(
                context,
              ).textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w800),
            ),
            const SizedBox(height: 5),
            Text(
              'Model confidence: ${(entry.confidence * 100).toStringAsFixed(1)}%',
            ),
            const SizedBox(height: 4),
            Text('Checked ${_formatDate(entry.createdAt)}'),
            if (entry.hasLocation) ...[
              const SizedBox(height: 8),
              Text(
                'Location: ${entry.latitude!.toStringAsFixed(5)}, ${entry.longitude!.toStringAsFixed(5)}',
              ),
            ],
            const SizedBox(height: 14),
            if (diseaseForLabel(entry.label) case final disease?) ...[
              Text(disease.summary),
              const SizedBox(height: 10),
              _BulletSection(title: 'Signs to watch for', items: disease.signs),
              const SizedBox(height: 10),
              _BulletSection(
                title: 'Possible crop impact',
                items: [disease.impact],
              ),
              const SizedBox(height: 10),
              _BulletSection(
                title: 'Practical next steps',
                items: disease.actions,
              ),
            ],
          ],
        ),
      ),
    ),
  );
}

class _MapPage extends StatefulWidget {
  const _MapPage({required this.entries});

  final List<HistoryEntry> entries;

  @override
  State<_MapPage> createState() => _MapPageState();
}

class _MapPageState extends State<_MapPage> {
  static const _cotabatoCenter = LatLng(6.90, 124.90);

  final _mapController = MapController();
  MbTilesTileProvider? _offlineTiles;
  bool _mapLoading = true;
  bool _offlineMode = false;
  bool _isImporting = false;
  bool _isGettingLocation = false;
  LatLng? _currentLocation;
  String? _tilePath;
  String _offlineAttribution =
      'Offline map source attribution is not provided in this file. Check its license.';
  String? _mapError;

  List<HistoryEntry> get _locatedEntries => widget.entries
      .where((entry) => entry.hasLocation)
      .toList(growable: false);

  @override
  void initState() {
    super.initState();
    _restoreOfflineMap();
  }

  Future<void> _restoreOfflineMap() async {
    try {
      final documents = await getApplicationDocumentsDirectory();
      final pathFile = File(
        '${documents.path}${Platform.pathSeparator}MusaCares${Platform.pathSeparator}offline-map-path.txt',
      );
      if (await pathFile.exists()) {
        final path = (await pathFile.readAsString()).trim();
        if (path.isNotEmpty && await File(path).exists()) {
          _offlineTiles = MbTilesTileProvider.fromPath(path: path);
          _tilePath = path;
          _offlineAttribution = _formatMapAttribution(
            _offlineTiles!.mbtiles.getMetadata().attributionHtml,
          );
          _offlineMode = true;
        }
      }
    } catch (error, stackTrace) {
      debugPrint('Offline map could not be opened: $error\n$stackTrace');
      _mapError = 'Offline map could not be opened: $error';
    } finally {
      if (mounted) setState(() => _mapLoading = false);
    }
  }

  Future<void> _chooseOfflineMap() async {
    if (_isImporting) return;
    setState(() {
      _isImporting = true;
      _mapError = null;
    });
    try {
      final files = await FilePicker.pickFiles(
        type: FileType.custom,
        allowedExtensions: const ['mbtiles'],
      );
      if (files.isEmpty) return;

      final documents = await getApplicationDocumentsDirectory();
      final mapsDirectory = Directory(
        '${documents.path}${Platform.pathSeparator}MusaCares${Platform.pathSeparator}maps',
      );
      await mapsDirectory.create(recursive: true);
      final fileName =
          'region-${DateTime.now().microsecondsSinceEpoch}.mbtiles';
      final destination = File(
        '${mapsDirectory.path}${Platform.pathSeparator}$fileName',
      );
      final selectedFile = files.first;
      final sourceStream = selectedFile.path == null
          ? selectedFile.xFile.openRead()
          : File(selectedFile.path!).openRead();
      await sourceStream.pipe(destination.openWrite());
      final provider = MbTilesTileProvider.fromPath(path: destination.path);
      final attribution = _formatMapAttribution(
        provider.mbtiles.getMetadata().attributionHtml,
      );
      final pathFile = File(
        '${documents.path}${Platform.pathSeparator}MusaCares${Platform.pathSeparator}offline-map-path.txt',
      );
      await pathFile.writeAsString(destination.path, flush: true);

      _offlineTiles?.dispose();
      if (mounted) {
        setState(() {
          _offlineTiles = provider;
          _tilePath = destination.path;
          _offlineAttribution = attribution;
          _offlineMode = true;
        });
      } else {
        provider.dispose();
      }
    } catch (error, stackTrace) {
      debugPrint('Offline MBTiles import failed: $error\n$stackTrace');
      if (mounted) {
        setState(() => _mapError = 'Could not load this map file: $error');
      }
    } finally {
      if (mounted) setState(() => _isImporting = false);
    }
  }

  Future<void> _showCurrentLocation() async {
    if (_isGettingLocation) return;
    setState(() {
      _isGettingLocation = true;
      _mapError = null;
    });
    try {
      final position = await _getCurrentPosition();
      if (!mounted) return;
      final location = LatLng(position.latitude, position.longitude);
      setState(() => _currentLocation = location);
      _mapController.move(location, 14);
    } catch (error, stackTrace) {
      debugPrint('Current map location is unavailable: $error\n$stackTrace');
      if (mounted) {
        setState(() => _mapError = 'Could not get your location: $error');
      }
    } finally {
      if (mounted) setState(() => _isGettingLocation = false);
    }
  }

  @override
  void didUpdateWidget(covariant _MapPage oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.entries.length != widget.entries.length &&
        _locatedEntries.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (!mounted) return;
        final lastEntry = _locatedEntries.first;
        _mapController.move(
          LatLng(lastEntry.latitude!, lastEntry.longitude!),
          12,
        );
      });
    }
  }

  @override
  void dispose() {
    _offlineTiles?.dispose();
    _mapController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final located = _locatedEntries;
    final center = located.isEmpty
        ? _cotabatoCenter
        : LatLng(located.first.latitude!, located.first.longitude!);
    final mapProvider = _offlineMode ? _offlineTiles : null;

    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
      children: [
        const _PageHeading(
          title: 'Map',
          subtitle:
              'Explore M’lang, Bagontapay, and Tulunan; view saved checks.',
        ),
        const SizedBox(height: 14),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const Icon(Icons.location_on_rounded, color: _darkGreen),
                    const SizedBox(width: 8),
                    Expanded(
                      child: Text(
                        '${located.length} mapped ${located.length == 1 ? 'check' : 'checks'}',
                        style: Theme.of(context).textTheme.titleMedium
                            ?.copyWith(fontWeight: FontWeight.w700),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 5),
                Text(
                  'After a classification, choose “Add location” to save a point with that check.',
                  style: Theme.of(context).textTheme.bodySmall,
                ),
                const SizedBox(height: 12),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    OutlinedButton.icon(
                      onPressed: _isImporting ? null : _chooseOfflineMap,
                      icon: _isImporting
                          ? const SizedBox(
                              height: 16,
                              width: 16,
                              child: CircularProgressIndicator(strokeWidth: 2),
                            )
                          : const Icon(Icons.folder_open_outlined),
                      label: Text(
                        _offlineTiles == null
                            ? 'Load offline map'
                            : 'Change offline map',
                      ),
                    ),
                    OutlinedButton.icon(
                      onPressed: _isGettingLocation
                          ? null
                          : _showCurrentLocation,
                      icon: _isGettingLocation
                          ? const SizedBox(
                              height: 16,
                              width: 16,
                              child: CircularProgressIndicator(strokeWidth: 2),
                            )
                          : const Icon(Icons.my_location_rounded),
                      label: const Text('My location'),
                    ),
                  ],
                ),
                const SizedBox(height: 4),
                Text(
                  'One-time GPS lookup only. No background tracking; GPS works offline, but needs a usable satellite signal.',
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: const Color(0xFF617168),
                  ),
                ),
                if (_tilePath != null) ...[
                  const SizedBox(height: 6),
                  Text(
                    _offlineMode
                        ? 'Using imported offline map region.'
                        : 'Offline map is ready.',
                    style: Theme.of(
                      context,
                    ).textTheme.bodySmall?.copyWith(color: _darkGreen),
                  ),
                  SwitchListTile.adaptive(
                    contentPadding: EdgeInsets.zero,
                    value: _offlineMode,
                    onChanged: (value) => setState(() => _offlineMode = value),
                    title: const Text('Use imported offline tiles'),
                    subtitle: const Text(
                      'Use this map region without internet.',
                    ),
                  ),
                ],
                if (_mapError case final error?) ...[
                  const SizedBox(height: 8),
                  Text(
                    error,
                    style: TextStyle(
                      color: Theme.of(context).colorScheme.error,
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        ClipRRect(
          borderRadius: BorderRadius.circular(20),
          child: SizedBox(
            height: 390,
            child: _mapLoading
                ? const Center(child: CircularProgressIndicator())
                : Stack(
                    children: [
                      FlutterMap(
                        mapController: _mapController,
                        options: MapOptions(
                          initialCenter: center,
                          initialZoom: located.isEmpty ? 10 : 12,
                          minZoom: 2,
                          maxZoom: 18,
                        ),
                        children: [
                          TileLayer(
                            key: ValueKey(mapProvider),
                            urlTemplate:
                                'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
                            userAgentPackageName:
                                'org.banana.banana_disease_detector',
                            tileProvider: mapProvider,
                          ),
                          MarkerLayer(
                            markers: [
                              for (final entry in located)
                                Marker(
                                  point: LatLng(
                                    entry.latitude!,
                                    entry.longitude!,
                                  ),
                                  width: 50,
                                  height: 56,
                                  child: GestureDetector(
                                    onTap: () =>
                                        _showHistoryDetails(context, entry),
                                    child: Column(
                                      children: [
                                        Icon(
                                          Icons.location_on,
                                          size: 42,
                                          color: _diseaseColor(entry.label),
                                          shadows: const [
                                            Shadow(
                                              blurRadius: 4,
                                              color: Colors.black26,
                                            ),
                                          ],
                                        ),
                                        Container(
                                          height: 6,
                                          width: 6,
                                          decoration: const BoxDecoration(
                                            color: Colors.white,
                                            shape: BoxShape.circle,
                                          ),
                                        ),
                                      ],
                                    ),
                                  ),
                                ),
                              if (_currentLocation case final location?)
                                Marker(
                                  point: location,
                                  width: 46,
                                  height: 46,
                                  child: Container(
                                    decoration: BoxDecoration(
                                      color: Colors.white,
                                      shape: BoxShape.circle,
                                      border: Border.all(
                                        color: _green,
                                        width: 3,
                                      ),
                                    ),
                                    child: const Icon(
                                      Icons.my_location_rounded,
                                      color: _darkGreen,
                                      size: 24,
                                    ),
                                  ),
                                ),
                            ],
                          ),
                          SimpleAttributionLayer.singleLink(
                            text: _offlineMode
                                ? _offlineAttribution
                                : '© OpenStreetMap contributors',
                          ),
                        ],
                      ),
                      if (located.isEmpty && _currentLocation == null)
                        Positioned(
                          left: 18,
                          right: 18,
                          top: 18,
                          child: IgnorePointer(
                            child: Card(
                              color: Colors.white.withValues(alpha: 0.94),
                              child: const Padding(
                                padding: EdgeInsets.all(12),
                                child: Text(
                                  'No checks have a saved location yet. Explore Cotabato while online.',
                                  textAlign: TextAlign.center,
                                ),
                              ),
                            ),
                          ),
                        ),
                    ],
                  ),
          ),
        ),
        const SizedBox(height: 10),
        Text(
          _offlineMode
              ? 'Offline map data stays on this phone. Import a properly licensed MBTiles file for the area you need.'
              : 'Map tiles load from OpenStreetMap when online. The markers and classification history are stored locally; this screen does not download tiles for offline use.',
          style: Theme.of(
            context,
          ).textTheme.bodySmall?.copyWith(color: const Color(0xFF617168)),
        ),
      ],
    );
  }
}

Future<Position> _getCurrentPosition() async {
  if (!await Geolocator.isLocationServiceEnabled()) {
    throw StateError('Turn on device location services and try again.');
  }
  var permission = await Geolocator.checkPermission();
  if (permission == LocationPermission.denied) {
    permission = await Geolocator.requestPermission();
  }
  if (permission == LocationPermission.denied) {
    throw StateError('Location permission was denied.');
  }
  if (permission == LocationPermission.deniedForever) {
    throw StateError('Location permission is disabled in app settings.');
  }
  return Geolocator.getCurrentPosition(
    locationSettings: const LocationSettings(
      accuracy: LocationAccuracy.high,
      timeLimit: Duration(seconds: 30),
    ),
  );
}

class _EmptyState extends StatelessWidget {
  const _EmptyState({
    required this.icon,
    required this.title,
    required this.message,
  });

  final IconData icon;
  final String title;
  final String message;

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(32),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Container(
              height: 76,
              width: 76,
              decoration: const BoxDecoration(
                color: _softGreen,
                shape: BoxShape.circle,
              ),
              child: Icon(icon, size: 34, color: _darkGreen),
            ),
            const SizedBox(height: 18),
            Text(
              title,
              style: Theme.of(
                context,
              ).textTheme.titleLarge?.copyWith(fontWeight: FontWeight.w800),
            ),
            const SizedBox(height: 6),
            Text(message, textAlign: TextAlign.center),
          ],
        ),
      ),
    );
  }
}

class _NoticeCard extends StatelessWidget {
  const _NoticeCard({
    required this.icon,
    required this.color,
    required this.message,
  });

  final IconData icon;
  final Color color;
  final String message;

  @override
  Widget build(BuildContext context) {
    return Card(
      color: color,
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Icon(icon, size: 20),
            const SizedBox(width: 10),
            Expanded(child: Text(message)),
          ],
        ),
      ),
    );
  }
}

class _BrandMark extends StatelessWidget {
  const _BrandMark({required this.size});

  final double size;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: size,
      width: size,
      child: DecoratedBox(
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          gradient: const LinearGradient(
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
            colors: [Color(0xFF35C477), _darkGreen],
          ),
          boxShadow: [
            BoxShadow(
              color: _green.withValues(alpha: 0.18),
              blurRadius: 18,
              offset: const Offset(0, 8),
            ),
          ],
        ),
        child: CustomPaint(
          painter: _LeafCrossPainter(),
          size: Size.square(size),
        ),
      ),
    );
  }
}

class _LeafCrossPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final scale = size.width;
    final leaf = ui.Path()
      ..moveTo(scale * 0.20, scale * 0.74)
      ..cubicTo(
        scale * 0.20,
        scale * 0.43,
        scale * 0.42,
        scale * 0.18,
        scale * 0.80,
        scale * 0.16,
      )
      ..cubicTo(
        scale * 0.78,
        scale * 0.49,
        scale * 0.59,
        scale * 0.78,
        scale * 0.26,
        scale * 0.84,
      )
      ..cubicTo(
        scale * 0.21,
        scale * 0.82,
        scale * 0.18,
        scale * 0.78,
        scale * 0.20,
        scale * 0.74,
      )
      ..close();
    canvas.drawPath(leaf, Paint()..color = Colors.white);

    final vein = Paint()
      ..color = _darkGreen.withValues(alpha: 0.55)
      ..strokeWidth = scale * 0.023
      ..strokeCap = StrokeCap.round;
    canvas.drawLine(
      Offset(scale * 0.27, scale * 0.78),
      Offset(scale * 0.76, scale * 0.21),
      vein,
    );

    final cross = Paint()..color = _darkGreen;
    final center = Offset(scale * 0.53, scale * 0.49);
    final arm = scale * 0.105;
    final thickness = scale * 0.055;
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromCenter(center: center, width: thickness, height: arm * 2),
        Radius.circular(thickness * 0.25),
      ),
      cross,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromCenter(center: center, width: arm * 2, height: thickness),
        Radius.circular(thickness * 0.25),
      ),
      cross,
    );
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => false;
}

class _PageHeading extends StatelessWidget {
  const _PageHeading({
    required this.title,
    required this.subtitle,
    this.trailing,
  });

  final String title;
  final String subtitle;
  final Widget? trailing;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                title,
                style: theme.textTheme.headlineSmall?.copyWith(
                  color: const Color(0xFF183D28),
                  fontWeight: FontWeight.w800,
                ),
              ),
              const SizedBox(height: 4),
              Text(
                subtitle,
                style: theme.textTheme.bodyMedium?.copyWith(
                  color: const Color(0xFF617168),
                ),
              ),
            ],
          ),
        ),
        if (trailing != null) ...[const SizedBox(width: 8), trailing!],
      ],
    );
  }
}

String _formatDate(DateTime dateTime) {
  final local = dateTime.toLocal();
  return '${local.year}-${local.month.toString().padLeft(2, '0')}-${local.day.toString().padLeft(2, '0')}  ${local.hour.toString().padLeft(2, '0')}:${local.minute.toString().padLeft(2, '0')}';
}

String _formatMapAttribution(String? attributionHtml) {
  if (attributionHtml == null || attributionHtml.trim().isEmpty) {
    return 'Offline map source attribution is not provided in this file. Check its license.';
  }
  final plainText = attributionHtml
      .replaceAll(RegExp(r'<[^>]*>'), ' ')
      .replaceAll('&copy;', '©')
      .replaceAll('&#169;', '©')
      .replaceAll('&amp;', '&')
      .replaceAll(RegExp(r'\s+'), ' ')
      .trim();
  return plainText.isEmpty
      ? 'Offline map source attribution is not provided in this file. Check its license.'
      : plainText;
}

Color _diseaseColor(String label) {
  switch (label.toLowerCase()) {
    case 'healthy':
      return _green;
    case 'moko':
      return const Color(0xFFB34343);
    case 'panama':
      return const Color(0xFF8A552D);
    case 'sigatoka':
      return const Color(0xFF8057AE);
    case 'cordana':
      return const Color(0xFF477E98);
    case 'pestalotiopsis':
      return const Color(0xFFCA7D2D);
    default:
      return _darkGreen;
  }
}
