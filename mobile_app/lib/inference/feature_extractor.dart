import 'dart:async';
import 'dart:ffi' as ffi;
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:opencv_dart/opencv.dart' as cv;
// OpenCV's public Dart API omits its global RNG seed function.
// ignore: implementation_imports
import 'package:dartcv4/src/g/core.g.dart' as ccore;
// ignore: implementation_imports
import 'package:dartcv4/src/core/base.dart' as cvbase;

const _rawGroups = <String>[
  'hsv_stats',
  'hsv_hist',
  'lab_stats',
  'lesion_features',
  'lesion_features_raw',
  'lesion_geometry',
  'glcm',
  'color_moments',
  'vegetation_indices',
  'enhanced_glcm',
  'lesion_morphology',
];

const _kmeansGroups = <String>[
  'hsv_stats',
  'hsv_hist',
  'lab_stats',
  'lesion_features',
  'lesion_features_raw',
  'lesion_geometry',
  'glcm',
  'color_moments',
  'vegetation_indices',
  'enhanced_glcm',
  'color_ratios',
];

const mobileFeatureCount = 296;

class MobileExtractionResult {
  const MobileExtractionResult({
    required this.features,
    required this.leafAreaRatio,
    required this.blurScore,
  });

  final List<double> features;
  final double leafAreaRatio;
  final double blurScore;
}

Future<MobileExtractionResult> extractMobileFeatures(
  Uint8List encodedImage,
) async {
  final transferableImage = TransferableTypedData.fromList([encodedImage]);
  final result = await Isolate.run(() {
    return _extractMobileFeatures(
      transferableImage.materialize().asUint8List(),
    );
  });
  return MobileExtractionResult(
    features: (result['features']! as List<Object?>).cast<double>(),
    leafAreaRatio: result['leafAreaRatio']! as double,
    blurScore: result['blurScore']! as double,
  );
}

Map<String, Object> _extractMobileFeatures(Uint8List encodedImage) {
  final original = cv.imdecode(encodedImage, cv.IMREAD_COLOR);
  if (original.isEmpty || original.rows == 0 || original.cols == 0) {
    original.dispose();
    throw const FormatException('The selected file is not a readable image.');
  }

  cv.Mat? isolated;
  cv.Mat? prepared;
  cv.Mat? segmented;
  try {
    isolated = _isolateLeaf(original);
    if (isolated == null) {
      throw const FormatException(
        'No suitable banana leaf was found. Try a clear photo with one leaf filling most of the frame.',
      );
    }

    final quality = _leafQuality(isolated);
    if (quality.$1 < 0.04) {
      throw const FormatException(
        'The leaf is too small in the photo. Move closer and try again.',
      );
    }
    if (quality.$2 < 8) {
      throw const FormatException(
        'The image is too blurry to analyze. Hold the phone steady and try again.',
      );
    }

    prepared = _preprocess(isolated);
    segmented = _segmentKmeans(prepared);
    final features = _extractSvmFeatures(prepared, segmented);
    if (features.length != mobileFeatureCount ||
        features.any((value) => !value.isFinite)) {
      throw StateError(
        'Feature extraction produced ${features.length} values; expected $mobileFeatureCount finite values.',
      );
    }
    return {
      'features': features,
      'leafAreaRatio': quality.$1,
      'blurScore': quality.$2,
    };
  } finally {
    segmented?.dispose();
    prepared?.dispose();
    isolated?.dispose();
    original.dispose();
  }
}

cv.Mat? _isolateLeaf(cv.Mat image) {
  cv.Mat? hsv;
  cv.Mat? mask;
  cv.Mat? green;
  cv.Mat? yellow;
  cv.Mat? brownOne;
  cv.Mat? brownTwo;
  cv.Mat? closeKernel;
  cv.Mat? openKernel;
  cv.Contours? contours;
  cv.VecVec4i? hierarchy;
  cv.Mat? cleanMask;
  cv.Mat? blurredMask;
  try {
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV);
    green = cv.inRangebyScalar(
      hsv,
      cv.Scalar(20, 25, 25),
      cv.Scalar(95, 255, 255),
    );
    yellow = cv.inRangebyScalar(
      hsv,
      cv.Scalar(10, 20, 30),
      cv.Scalar(40, 255, 255),
    );
    brownOne = cv.inRangebyScalar(
      hsv,
      cv.Scalar(0, 20, 20),
      cv.Scalar(20, 255, 220),
    );
    brownTwo = cv.inRangebyScalar(
      hsv,
      cv.Scalar(160, 20, 20),
      cv.Scalar(179, 255, 220),
    );
    mask = cv.bitwiseOR(green, yellow);
    green.dispose();
    green = null;
    yellow.dispose();
    yellow = null;
    final withBrownOne = cv.bitwiseOR(mask, brownOne);
    mask.dispose();
    mask = withBrownOne;
    brownOne.dispose();
    brownOne = null;
    final completeMask = cv.bitwiseOR(mask, brownTwo);
    mask.dispose();
    mask = completeMask;
    brownTwo.dispose();
    brownTwo = null;

    closeKernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15));
    openKernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9));
    final closed = _morphologyEx(
      mask,
      cv.MORPH_CLOSE,
      closeKernel,
      iterations: 2,
    );
    mask.dispose();
    mask = _morphologyEx(closed, cv.MORPH_OPEN, openKernel);
    closed.dispose();

    final contourInput = mask.clone();
    late final (cv.Contours, cv.VecVec4i) contourResult;
    try {
      contourResult = cv.findContours(
        contourInput,
        cv.RETR_EXTERNAL,
        cv.CHAIN_APPROX_SIMPLE,
      );
    } finally {
      contourInput.dispose();
    }
    contours = contourResult.$1;
    hierarchy = contourResult.$2;
    if (contours.isEmpty) return null;

    final imageArea = image.rows * image.cols;
    var bestIndex = -1;
    var bestScore = -1.0;
    for (var index = 0; index < contours.length; index++) {
      final contour = contours[index];
      final area = cv.contourArea(contour);
      if (area < imageArea * 0.03) continue;
      final rect = cv.boundingRect(contour);
      final width = rect.width;
      final height = rect.height;
      final rectArea = width * height;
      rect.dispose();
      if (rectArea == 0) continue;
      final fillRatio = area / rectArea;
      final aspectRatio =
          math.max(width, height) / math.max(1, math.min(width, height));
      var score = area;
      if (aspectRatio >= 1.4) score *= 1.4;
      if (fillRatio >= 0.35) score *= 1.2;
      if (score > bestScore) {
        bestScore = score;
        bestIndex = index;
      }
    }
    if (bestIndex < 0) return null;

    cleanMask = cv.Mat.zeros(image.rows, image.cols, cv.MatType.CV_8UC1);
    cv.drawContours(
      cleanMask,
      contours,
      bestIndex,
      cv.Scalar.all(255),
      thickness: -1,
    );
    blurredMask = cv.gaussianBlur(cleanMask, (11, 11), 0);
    return cv.bitwiseAND(image, image, mask: blurredMask);
  } finally {
    blurredMask?.dispose();
    cleanMask?.dispose();
    hierarchy?.dispose();
    contours?.dispose();
    openKernel?.dispose();
    closeKernel?.dispose();
    brownTwo?.dispose();
    brownOne?.dispose();
    yellow?.dispose();
    green?.dispose();
    mask?.dispose();
    hsv?.dispose();
  }
}

(double, double) _leafQuality(cv.Mat isolated) {
  cv.Mat? gray;
  cv.Mat? laplacian;
  try {
    gray = cv.cvtColor(isolated, cv.COLOR_BGR2GRAY);
    final grayValues = gray.data;
    var leafCount = 0;
    for (final pixel in grayValues) {
      if (pixel > 10) leafCount++;
    }
    final leafAreaRatio = leafCount / math.max(grayValues.length, 1);
    laplacian = cv.laplacian(gray, cv.MatType.CV_64FC1.value);
    final laplacianData = laplacian.dataPtr.cast<ffi.Double>().asTypedList(
      laplacian.total,
    );
    final blurScore = _variance(laplacianData);
    return (leafAreaRatio, blurScore.isFinite ? blurScore : 0.0);
  } finally {
    laplacian?.dispose();
    gray?.dispose();
  }
}

cv.Mat _preprocess(cv.Mat isolated) {
  cv.Mat? resized;
  cv.Mat? blurred;
  cv.Mat? lab;
  cv.VecMat? channels;
  cv.CLAHE? clahe;
  cv.Mat? enhancedLightness;
  cv.Mat? merged;
  try {
    resized = cv.resize(isolated, (256, 256), interpolation: cv.INTER_AREA);
    blurred = cv.gaussianBlur(resized, (5, 5), 0);
    lab = cv.cvtColor(blurred, cv.COLOR_BGR2Lab);
    channels = cv.split(lab);
    clahe = cv.createCLAHE(clipLimit: 2.0, tileGridSize: (8, 8));
    enhancedLightness = clahe.apply(channels[0]);
    final mergedChannels = cv.VecMat.fromList([
      enhancedLightness,
      channels[1],
      channels[2],
    ]);
    merged = cv.merge(mergedChannels);
    mergedChannels.dispose();
    return cv.cvtColor(merged, cv.COLOR_Lab2BGR);
  } finally {
    merged?.dispose();
    enhancedLightness?.dispose();
    clahe?.dispose();
    channels?.dispose();
    lab?.dispose();
    blurred?.dispose();
    resized?.dispose();
  }
}

cv.Mat _segmentKmeans(cv.Mat image) {
  cv.Mat? lab;
  cv.Mat? gray;
  cv.Mat? samples;
  cv.Mat? labels;
  cv.Mat? centers;
  try {
    lab = cv.cvtColor(image, cv.COLOR_BGR2Lab);
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY);
    final grayValues = gray.data;
    final labValues = lab.data;
    final selectedIndices = <int>[];
    for (var index = 0; index < grayValues.length; index++) {
      if (grayValues[index] > 8) selectedIndices.add(index);
    }
    if (selectedIndices.length < 100) {
      selectedIndices
        ..clear()
        ..addAll(List<int>.generate(grayValues.length, (index) => index));
    }

    final sampleValues = <double>[];
    for (final index in selectedIndices) {
      final offset = index * 3;
      sampleValues
        ..add(labValues[offset].toDouble())
        ..add(labValues[offset + 1].toDouble())
        ..add(labValues[offset + 2].toDouble());
    }
    samples = cv.Mat.fromList(
      selectedIndices.length,
      3,
      cv.MatType.CV_32FC1,
      sampleValues,
    );
    labels = cv.Mat.empty();
    cvbase.cvRun(() => ccore.cv_setRNGSeed(42));
    final result = cv.kmeans(
      samples,
      4,
      labels,
      (3, 30, 1.0),
      5,
      cv.KMEANS_PP_CENTERS,
    );
    centers = result.$3;
    final labelValues = result.$2.dataPtr.cast<ffi.Int32>().asTypedList(
      selectedIndices.length,
    );
    final centerValues = centers.dataPtr.cast<ffi.Float>().asTypedList(
      centers.total,
    );
    final segmentedLab = Uint8List(image.rows * image.cols * 3);
    for (
      var sampleIndex = 0;
      sampleIndex < selectedIndices.length;
      sampleIndex++
    ) {
      final pixelOffset = selectedIndices[sampleIndex] * 3;
      final centerOffset = labelValues[sampleIndex] * 3;
      segmentedLab[pixelOffset] = centerValues[centerOffset]
          .toInt()
          .clamp(0, 255)
          .toInt();
      segmentedLab[pixelOffset + 1] = centerValues[centerOffset + 1]
          .toInt()
          .clamp(0, 255)
          .toInt();
      segmentedLab[pixelOffset + 2] = centerValues[centerOffset + 2]
          .toInt()
          .clamp(0, 255)
          .toInt();
    }
    final labImage = cv.Mat.fromList(
      image.rows,
      image.cols,
      cv.MatType.CV_8UC3,
      segmentedLab,
    );
    try {
      return cv.cvtColor(labImage, cv.COLOR_Lab2BGR);
    } finally {
      labImage.dispose();
    }
  } finally {
    centers?.dispose();
    labels?.dispose();
    samples?.dispose();
    gray?.dispose();
    lab?.dispose();
  }
}

List<double> _extractSvmFeatures(cv.Mat raw, cv.Mat segmented) {
  final rawFeatures = _ImageFeatures(raw);
  final kmeansFeatures = _ImageFeatures(segmented);
  try {
    final rawGroups = rawFeatures.extract();
    final kmeansGroups = kmeansFeatures.extract();
    kmeansGroups['lesion_features_raw'] = rawGroups['lesion_features']!;
    kmeansGroups['lesion_geometry'] = rawGroups['lesion_geometry']!;

    final output = <double>[];
    for (final group in _rawGroups) {
      output.addAll(rawGroups[group]!);
    }
    for (final group in _kmeansGroups) {
      output.addAll(kmeansGroups[group]!);
    }
    return output;
  } finally {
    kmeansFeatures.dispose();
    rawFeatures.dispose();
  }
}

class _ImageFeatures {
  _ImageFeatures(this.image) {
    hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV);
    lab = cv.cvtColor(image, cv.COLOR_BGR2Lab);
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY);
    binaryMask = _leafBinaryMask(gray);
    final kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (15, 15));
    final borderValue = cv.morphologyDefaultBorderValue();
    try {
      interiorMask = cv.erode(binaryMask, kernel, borderValue: borderValue);
      if (interiorMask.countNoneZero < 500) {
        interiorMask.dispose();
        interiorMask = binaryMask.clone();
      }
    } finally {
      borderValue.dispose();
      kernel.dispose();
    }
    lesionMask = _makeLesionMask(hsv, interiorMask);
    lesionMeasurements = _measureLesions(lesionMask);
  }

  final cv.Mat image;
  late final cv.Mat hsv;
  late final cv.Mat lab;
  late final cv.Mat gray;
  late final cv.Mat binaryMask;
  late final cv.Mat interiorMask;
  late final cv.Mat lesionMask;
  late final List<_LesionMeasurement> lesionMeasurements;

  Map<String, List<double>> extract() => {
    'hsv_stats': _hsvStats(),
    'hsv_hist': _hsvHistogram(),
    'lab_stats': _labStats(),
    'lesion_features': _lesionFeatures(),
    'lesion_features_raw': _lesionFeatures(),
    'lesion_geometry': _lesionGeometry(),
    'glcm': _textureFeatures(),
    'color_moments': _colorMoments(),
    'vegetation_indices': _vegetationIndices(),
    'enhanced_glcm': _enhancedGlcm(),
    'lesion_morphology': _lesionMorphology(),
    'color_ratios': _colorRatios(),
  };

  List<double> _hsvStats() {
    final values = hsv.data;
    final channels = _channelArrays(values, 3);
    return [for (final channel in channels) ..._meanStd(channel)];
  }

  List<double> _hsvHistogram() {
    final values = hsv.data;
    final histograms = <List<double>>[
      List<double>.filled(16, 0),
      List<double>.filled(16, 0),
      List<double>.filled(16, 0),
    ];
    for (var i = 0; i < hsv.total; i++) {
      for (var channel = 0; channel < 3; channel++) {
        final range = channel == 0 ? 180 : 256;
        final bin = math.min(15, values[i * 3 + channel] * 16 ~/ range);
        histograms[channel][bin] += 1;
      }
    }
    for (final histogram in histograms) {
      final count = histogram.fold<double>(0, (sum, value) => sum + value);
      for (var i = 0; i < histogram.length; i++) {
        histogram[i] /= count + 1e-8;
      }
    }
    return histograms.expand((values) => values).toList();
  }

  List<double> _labStats() {
    final mask = interiorMask.data;
    final values = lab.data;
    final channels = [<double>[], <double>[], <double>[]];
    for (var i = 0; i < mask.length; i++) {
      if (mask[i] == 0) continue;
      for (var channel = 0; channel < 3; channel++) {
        channels[channel].add(values[i * 3 + channel].toDouble());
      }
    }
    if (channels[0].isEmpty) return List<double>.filled(12, 0);
    final features = <double>[];
    for (final channel in channels) {
      features
        ..add(_mean(channel))
        ..add(_std(channel))
        ..add(_percentile(channel, 0.1))
        ..add(_percentile(channel, 0.9));
    }
    return features;
  }

  List<double> _lesionFeatures() {
    final mask = interiorMask.data;
    final lesion = lesionMask.data;
    final hue = _channel(hsv, 0);
    final saturation = _channel(hsv, 1);
    final value = _channel(hsv, 2);
    final leafCount = math.max(1, mask.where((pixel) => pixel > 0).length);
    final areas = _connectedComponentAreas();
    final lesionHue = <double>[];
    final lesionSaturation = <double>[];
    final lesionValue = <double>[];
    var lesionCount = 0;
    for (var i = 0; i < lesion.length; i++) {
      if (lesion[i] == 0) continue;
      lesionCount++;
      lesionHue.add(hue[i].toDouble());
      lesionSaturation.add(saturation[i].toDouble());
      lesionValue.add(value[i].toDouble());
    }
    final areaRatios = areas.isEmpty
        ? <double>[0]
        : areas.map((area) => area / leafCount).toList();
    final hues = lesionHue.isEmpty ? <double>[0] : lesionHue;
    final saturations = lesionSaturation.isEmpty
        ? <double>[0]
        : lesionSaturation;
    final values = lesionValue.isEmpty ? <double>[0] : lesionValue;
    return [
      lesionCount / leafCount,
      areas.length.toDouble(),
      _mean(areaRatios),
      _maximum(areaRatios),
      _mean(hues),
      _std(hues),
      _mean(saturations),
      _mean(values),
      _std(values),
      lesionCount / math.max(image.rows * image.cols, 1),
    ];
  }

  List<double> _lesionGeometry() {
    if (lesionMeasurements.isEmpty) return List<double>.filled(8, 0);
    final areas = lesionMeasurements.map((item) => item.area).toList();
    final ratios = lesionMeasurements.map((item) => item.aspectRatio).toList();
    final angles = lesionMeasurements.map((item) => item.angle).toList();
    final leafCount = math.max(1, interiorMask.countNoneZero);
    return [
      areas.length.toDouble(),
      _mean(areas),
      _maximum(areas),
      _mean(ratios),
      _maximum(ratios),
      _mean(angles),
      _std(angles),
      areas.fold<double>(0, (sum, area) => sum + area) / leafCount,
    ];
  }

  List<double> _lesionMorphology() {
    if (lesionMeasurements.isEmpty) return List<double>.filled(8, 0);
    final areas = lesionMeasurements.map((item) => item.area).toList();
    final circularities = lesionMeasurements
        .map((item) => item.circularity)
        .where((value) => value != null)
        .cast<double>()
        .toList();
    final aspectRatios = lesionMeasurements
        .map((item) => item.aspectRatio)
        .toList();
    return [
      areas.length.toDouble(),
      _mean(areas),
      _std(areas),
      circularities.isEmpty ? 0 : _mean(circularities),
      circularities.isEmpty ? 0 : circularities.reduce(math.max),
      _mean(aspectRatios),
      _std(aspectRatios),
      areas.fold<double>(0, (sum, area) => sum + area) /
          math.max(1, interiorMask.countNoneZero),
    ];
  }

  List<double> _textureFeatures() {
    final mask = interiorMask.data;
    if (mask.where((pixel) => pixel > 0).length < 100) {
      return List<double>.filled(6, 0);
    }
    final grayBlurred = _maskedGrayBlur();
    cv.Mat? sobelX;
    cv.Mat? sobelY;
    cv.Mat? laplacian;
    try {
      final maskedGray = _zeroOutsideMask(grayBlurred, mask);
      try {
        sobelX = cv.sobel(
          maskedGray,
          cv.MatType.CV_64FC1.value,
          1,
          0,
          ksize: 3,
        );
        sobelY = cv.sobel(
          maskedGray,
          cv.MatType.CV_64FC1.value,
          0,
          1,
          ksize: 3,
        );
        laplacian = cv.laplacian(maskedGray, cv.MatType.CV_64FC1.value);
      } finally {
        maskedGray.dispose();
      }
      final xValues = _doubleValues(sobelX);
      final yValues = _doubleValues(sobelY);
      final lapValues = _doubleValues(laplacian);
      final grayValues = grayBlurred.data;
      final magnitude = <double>[];
      final lapMasked = <double>[];
      final grayMasked = <double>[];
      for (var i = 0; i < mask.length; i++) {
        if (mask[i] == 0) continue;
        magnitude.add(
          math.sqrt(xValues[i] * xValues[i] + yValues[i] * yValues[i]),
        );
        lapMasked.add(lapValues[i]);
        grayMasked.add(grayValues[i].toDouble());
      }
      return [
        _mean(magnitude),
        _std(magnitude),
        _mean(lapMasked),
        _variance(lapMasked),
        _correlation(grayMasked, magnitude),
        _mean(lapMasked.map((value) => value.abs()).toList()),
      ];
    } finally {
      laplacian?.dispose();
      sobelY?.dispose();
      sobelX?.dispose();
      grayBlurred.dispose();
    }
  }

  List<double> _colorMoments() {
    final channels = _channelArrays(hsv.data, 3);
    final features = <double>[];
    for (final channel in channels) {
      final mean = _mean(channel);
      var variance = 0.0;
      var third = 0.0;
      var fourth = 0.0;
      for (final value in channel) {
        final difference = value - mean;
        final square = difference * difference;
        variance += square;
        third += square * difference;
        fourth += square * square;
      }
      final count = channel.length;
      features
        ..add(mean)
        ..add(variance / count)
        ..add(third / count)
        ..add(fourth / count);
    }
    return features;
  }

  List<double> _vegetationIndices() {
    final mask = interiorMask.data;
    final bgr = image.data;
    final ndvi = <double>[];
    final rgRatio = <double>[];
    final bgRatio = <double>[];
    final exg = <double>[];
    final exr = <double>[];
    final cive = <double>[];
    for (var i = 0; i < mask.length; i++) {
      if (mask[i] == 0) continue;
      final b = bgr[i * 3] / 255.0;
      final g = bgr[i * 3 + 1] / 255.0;
      final r = bgr[i * 3 + 2] / 255.0;
      final safeR = r == 0 ? 1e-8 : r;
      final safeG = g == 0 ? 1e-8 : g;
      final safeB = b == 0 ? 1e-8 : b;
      ndvi.add((g - r) / (g + r + 1e-8));
      rgRatio.add(safeR / (safeG + 1e-8));
      bgRatio.add(safeB / (safeG + 1e-8));
      exg.add(2 * g - r - b);
      exr.add(1.4 * r - g);
      cive.add(0.441 * r - 0.811 * g + 0.385 * b + 18.78745);
    }
    if (ndvi.isEmpty) return List<double>.filled(14, 0);
    return [
      for (final values in [ndvi, ndvi, rgRatio, bgRatio, exg, exr, cive]) ...[
        _mean(values),
        _std(values),
      ],
    ];
  }

  List<double> _enhancedGlcm() {
    final mask = interiorMask.data;
    final count = mask.where((pixel) => pixel > 0).length;
    if (count < 100) return List<double>.filled(12, 0);
    final grayBlurred = _maskedGrayBlur();
    cv.Mat? normalized;
    cv.Mat? sobelX;
    cv.Mat? sobelY;
    cv.Mat? laplacian;
    try {
      final masked = _zeroOutsideMask(grayBlurred, mask);
      try {
        final values = masked.data;
        var maximum = 0;
        for (final value in values) {
          if (value > maximum) maximum = value;
        }
        if (maximum == 0) return List<double>.filled(12, 0);
        final normalizedBytes = Uint8List(values.length);
        for (var i = 0; i < values.length; i++) {
          normalizedBytes[i] = (values[i] / maximum * 255)
              .toInt()
              .clamp(0, 255)
              .toInt();
        }
        normalized = cv.Mat.fromList(
          image.rows,
          image.cols,
          cv.MatType.CV_8UC1,
          normalizedBytes,
        );
      } finally {
        masked.dispose();
      }
      sobelX = cv.sobel(normalized, cv.MatType.CV_64FC1.value, 1, 0, ksize: 3);
      sobelY = cv.sobel(normalized, cv.MatType.CV_64FC1.value, 0, 1, ksize: 3);
      laplacian = cv.laplacian(normalized, cv.MatType.CV_64FC1.value);
      final xValues = _doubleValues(sobelX);
      final yValues = _doubleValues(sobelY);
      final lapValues = _doubleValues(laplacian);
      final normValues = normalized.data;
      final magnitude = <double>[];
      final direction = <double>[];
      final graySelected = <double>[];
      final magnitudeSelected = <double>[];
      final directionSelected = <double>[];
      final xSelected = <double>[];
      final ySelected = <double>[];
      for (var i = 0; i < mask.length; i++) {
        if (mask[i] == 0) continue;
        final x = xValues[i];
        final y = yValues[i];
        final mag = math.sqrt(x * x + y * y);
        final angle = math.atan2(y, x);
        magnitude.add(mag);
        direction.add(angle);
        graySelected.add(normValues[i].toDouble());
        magnitudeSelected.add(mag);
        directionSelected.add(angle);
        xSelected.add(x.abs());
        ySelected.add(y.abs());
      }
      return [
        _mean(magnitude),
        _std(magnitude),
        _mean(direction),
        _std(direction),
        _mean(graySelected),
        _std(graySelected),
        _variance(lapValues),
        _mean(xSelected),
        _mean(ySelected),
        _correlation(graySelected, magnitudeSelected),
        _correlation(graySelected, directionSelected),
        magnitudeSelected.length / count,
      ];
    } finally {
      laplacian?.dispose();
      sobelY?.dispose();
      sobelX?.dispose();
      normalized?.dispose();
      grayBlurred.dispose();
    }
  }

  List<double> _colorRatios() {
    final mask = interiorMask.data;
    final bgr = image.data;
    final ratios = List<List<double>>.generate(6, (_) => <double>[]);
    for (var i = 0; i < mask.length; i++) {
      if (mask[i] == 0) continue;
      final b = bgr[i * 3] / 255.0;
      final g = bgr[i * 3 + 1] / 255.0;
      final r = bgr[i * 3 + 2] / 255.0;
      final safeR = r == 0 ? 1e-8 : r;
      final safeG = g == 0 ? 1e-8 : g;
      final safeB = b == 0 ? 1e-8 : b;
      ratios[0].add(safeR / safeG);
      ratios[1].add(safeR / safeB);
      ratios[2].add(safeG / safeB);
      ratios[3].add(safeG / safeR);
      ratios[4].add(safeB / safeR);
      ratios[5].add(safeB / safeG);
    }
    if (ratios[0].isEmpty) return List<double>.filled(12, 0);
    return [
      for (final values in ratios) ...[_mean(values), _std(values)],
    ];
  }

  List<double> _connectedComponentAreas() {
    cv.Mat? labels;
    cv.Mat? stats;
    cv.Mat? centroids;
    try {
      labels = cv.Mat.empty();
      stats = cv.Mat.empty();
      centroids = cv.Mat.empty();
      final componentCount = cv.connectedComponentsWithStats(
        lesionMask,
        labels,
        stats,
        centroids,
        8,
        cv.MatType.CV_32SC1.value,
        cv.CCL_DEFAULT,
      );
      return [
        for (var i = 1; i < componentCount; i++)
          stats.atI32(i, i1: cv.CC_STAT_AREA).toDouble(),
      ];
    } finally {
      centroids?.dispose();
      stats?.dispose();
      labels?.dispose();
    }
  }

  cv.Mat _maskedGrayBlur() {
    final maskedGray = cv.bitwiseAND(gray, gray, mask: interiorMask);
    try {
      return cv.gaussianBlur(maskedGray, (5, 5), 0);
    } finally {
      maskedGray.dispose();
    }
  }

  cv.Mat _zeroOutsideMask(cv.Mat source, Uint8List mask) {
    final bytes = source.data;
    for (var i = 0; i < bytes.length; i++) {
      if (mask[i] == 0) bytes[i] = 0;
    }
    return source.clone();
  }

  void dispose() {
    lesionMask.dispose();
    interiorMask.dispose();
    binaryMask.dispose();
    gray.dispose();
    lab.dispose();
    hsv.dispose();
  }
}

List<_LesionMeasurement> _measureLesions(cv.Mat mask) {
  cv.Contours? contours;
  cv.VecVec4i? hierarchy;
  try {
    final contourInput = mask.clone();
    late final (cv.Contours, cv.VecVec4i) result;
    try {
      result = cv.findContours(
        contourInput,
        cv.RETR_EXTERNAL,
        cv.CHAIN_APPROX_SIMPLE,
      );
    } finally {
      contourInput.dispose();
    }
    contours = result.$1;
    hierarchy = result.$2;
    final measurements = <_LesionMeasurement>[];
    for (var i = 0; i < contours.length; i++) {
      final contour = contours[i];
      final area = cv.contourArea(contour);
      if (area < 4) continue;
      final rect = cv.boundingRect(contour);
      final width = rect.width;
      final height = rect.height;
      rect.dispose();
      final longSide = math.max(width, height);
      final shortSide = math.max(math.min(width, height), 1);
      final rotated = cv.minAreaRect(contour);
      final angle = rotated.angle;
      rotated.dispose();
      final perimeter = cv.arcLength(contour, true);
      final circularity = perimeter > 0
          ? (4 * math.pi * area) / (perimeter * perimeter)
          : null;
      measurements.add(
        _LesionMeasurement(
          area: area,
          aspectRatio: longSide / shortSide,
          angle: angle,
          circularity: circularity,
        ),
      );
    }
    return measurements;
  } finally {
    hierarchy?.dispose();
    contours?.dispose();
  }
}

class _LesionMeasurement {
  const _LesionMeasurement({
    required this.area,
    required this.aspectRatio,
    required this.angle,
    required this.circularity,
  });

  final double area;
  final double aspectRatio;
  final double angle;
  final double? circularity;
}

cv.Mat _leafBinaryMask(cv.Mat gray) {
  cv.Mat? thresholded;
  cv.Mat? kernel;
  try {
    thresholded = cv.threshold(gray, 8, 255, cv.THRESH_BINARY).$2;
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7));
    final closed = _morphologyEx(
      thresholded,
      cv.MORPH_CLOSE,
      kernel,
      iterations: 2,
    );
    try {
      return _morphologyEx(closed, cv.MORPH_OPEN, kernel);
    } finally {
      closed.dispose();
    }
  } finally {
    kernel?.dispose();
    thresholded?.dispose();
  }
}

cv.Mat _makeLesionMask(cv.Mat hsv, cv.Mat leafMask) {
  final hsvValues = hsv.data;
  final leafValues = leafMask.data;
  final lesionBytes = Uint8List(leafValues.length);
  for (var i = 0; i < leafValues.length; i++) {
    if (leafValues[i] == 0) continue;
    final hue = hsvValues[i * 3];
    final saturation = hsvValues[i * 3 + 1];
    final value = hsvValues[i * 3 + 2];
    final sigatoka =
        hue >= 10 &&
        hue <= 30 &&
        saturation >= 50 &&
        saturation <= 180 &&
        value >= 80 &&
        value <= 200;
    final pestalotiopsis = value < 50 && saturation >= 20;
    if (sigatoka || pestalotiopsis) lesionBytes[i] = 255;
  }
  final lesion = cv.Mat.fromList(
    leafMask.rows,
    leafMask.cols,
    cv.MatType.CV_8UC1,
    lesionBytes,
  );
  final kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3));
  try {
    return _morphologyEx(lesion, cv.MORPH_OPEN, kernel);
  } finally {
    kernel.dispose();
    lesion.dispose();
  }
}

cv.Mat _morphologyEx(
  cv.Mat source,
  int operation,
  cv.Mat kernel, {
  int iterations = 1,
}) {
  final borderValue = cv.morphologyDefaultBorderValue();
  try {
    return cv.morphologyEx(
      source,
      operation,
      kernel,
      iterations: iterations,
      borderValue: borderValue,
    );
  } finally {
    borderValue.dispose();
  }
}

Uint8List _channel(cv.Mat image, int channel) {
  final source = image.data;
  final values = Uint8List(image.total);
  for (var i = 0; i < values.length; i++) {
    values[i] = source[i * image.channels + channel];
  }
  return values;
}

List<Uint8List> _channelArrays(Uint8List values, int channels) => [
  for (var channel = 0; channel < channels; channel++)
    Uint8List.fromList([
      for (var i = channel; i < values.length; i += channels) values[i],
    ]),
];

List<double> _doubleValues(cv.Mat matrix) => matrix.dataPtr
    .cast<ffi.Double>()
    .asTypedList(matrix.total * matrix.channels)
    .toList(growable: false);

List<double> _meanStd(List<num> values) => [_mean(values), _std(values)];

double _mean(List<num> values) {
  if (values.isEmpty) return 0;
  var sum = 0.0;
  for (final value in values) {
    sum += value;
  }
  return sum / values.length;
}

double _variance(List<num> values) {
  if (values.isEmpty) return 0;
  final mean = _mean(values);
  var sum = 0.0;
  for (final value in values) {
    final difference = value - mean;
    sum += difference * difference;
  }
  return sum / values.length;
}

double _std(List<num> values) => math.sqrt(_variance(values));

double _percentile(List<double> values, double fraction) {
  if (values.isEmpty) return 0;
  final sorted = List<double>.from(values)..sort();
  final position = (sorted.length - 1) * fraction;
  final lower = position.floor();
  final upper = position.ceil();
  if (lower == upper) return sorted[lower];
  final ratio = position - lower;
  return sorted[lower] * (1 - ratio) + sorted[upper] * ratio;
}

double _correlation(List<double> first, List<double> second) {
  if (first.length != second.length || first.length < 2) return 0;
  final meanFirst = _mean(first);
  final meanSecond = _mean(second);
  var covariance = 0.0;
  var varianceFirst = 0.0;
  var varianceSecond = 0.0;
  for (var i = 0; i < first.length; i++) {
    final firstDifference = first[i] - meanFirst;
    final secondDifference = second[i] - meanSecond;
    covariance += firstDifference * secondDifference;
    varianceFirst += firstDifference * firstDifference;
    varianceSecond += secondDifference * secondDifference;
  }
  final denominator = math.sqrt(varianceFirst * varianceSecond);
  return denominator == 0 ? 0 : covariance / denominator;
}

double _maximum(List<double> values) =>
    values.reduce((first, second) => first > second ? first : second);
