class DiseaseInfo {
  const DiseaseInfo({
    required this.label,
    required this.pathogen,
    required this.summary,
    required this.signs,
    required this.impact,
    required this.actions,
    required this.imageAsset,
  });

  final String label;
  final String pathogen;
  final String summary;
  final List<String> signs;
  final String impact;
  final List<String> actions;
  final String imageAsset;
}

const diseaseCatalog = <DiseaseInfo>[
  DiseaseInfo(
    label: 'Cordana',
    pathogen: 'Neocordana musae (fungus)',
    summary:
        'Cordana leaf spot can affect banana leaves, often becoming more noticeable on older foliage. Visual symptoms overlap with other leaf disorders, so a photo alone cannot confirm the cause.',
    signs: [
      'Large oval or irregular brown spots',
      'Pale yellow margins around some lesions',
      'Spots that enlarge and may merge on older leaves',
    ],
    impact:
        'Severe spotting can reduce green leaf area and photosynthesis, which may affect fruit filling; it does not by itself establish that a plant will die.',
    actions: [
      'Remove badly affected leaves using clean tools where local guidance recommends it.',
      'Reduce prolonged leaf wetness and improve airflow around plants.',
      'Ask an agricultural extension worker to confirm the diagnosis before treatment.',
    ],
    imageAsset: 'assets/diseases/cordana.jpg',
  ),
  DiseaseInfo(
    label: 'Moko',
    pathogen: 'Ralstonia solanacearum species complex (bacterium)',
    summary:
        'Moko is a serious bacterial wilt of banana. Symptoms may resemble other wilts and require expert confirmation; follow local plant-health reporting requirements.',
    signs: [
      'Yellowing, drooping, or wilting leaves',
      'Possible brown discoloration in vascular tissues',
      'Premature fruit ripening or internal fruit discoloration in some cases',
    ],
    impact:
        'The infection can wilt and kill plants, damage bunches, and spread through contaminated planting material or tools, causing substantial crop and production losses.',
    actions: [
      'Avoid moving suckers, soil, water, or plant material from a suspected area.',
      'Clean and disinfect tools and footwear between affected and healthy areas.',
      'Contact a local agricultural extension or plant-health authority promptly.',
    ],
    imageAsset: 'assets/diseases/moko.jpg',
  ),
  DiseaseInfo(
    label: 'Panama',
    pathogen: 'Fusarium oxysporum f. sp. cubense (fungus)',
    summary:
        'Panama disease (Fusarium wilt) affects the plant vascular system and can persist in infested soil. A leaf image cannot identify the strain or confirm this disease.',
    signs: [
      'Yellowing that often begins on older leaves',
      'Leaves may wilt, droop, and eventually collapse',
      'Reddish-brown vascular discoloration may be visible inside the pseudostem',
    ],
    impact:
        'Affected plants can lose leaves, wilt, and die, reducing the stand and harvest. Infested soil can also limit future planting choices and prolong production losses.',
    actions: [
      'Do not move soil, water, or planting material from a suspected site.',
      'Use clean planting material and follow strict farm hygiene.',
      'Seek local expert confirmation; follow official containment guidance.',
    ],
    imageAsset: 'assets/diseases/panama.jpg',
  ),
  DiseaseInfo(
    label: 'Pestalotiopsis',
    pathogen: 'Pestalotiopsis species (fungi)',
    summary:
        'Pestalotiopsis-associated leaf spots can occur on banana foliage. The genus includes several fungi, and symptoms are not specific enough for a photo-based confirmation.',
    signs: [
      'Brown or gray leaf lesions, sometimes with darker margins',
      'Lesions may expand or merge as leaf tissue deteriorates',
      'Patterns can overlap with other fungal or environmental damage',
    ],
    impact:
        'Extensive leaf damage can reduce functional foliage and photosynthesis, potentially affecting bunch development and yield when disease is severe.',
    actions: [
      'Avoid unnecessary leaf wetness and remove affected debris when appropriate.',
      'Disinfect pruning tools and avoid spreading plant material between plots.',
      'Ask an extension specialist to confirm the cause before applying a treatment.',
    ],
    imageAsset: 'assets/diseases/pestalotiopsis.jpg',
  ),
  DiseaseInfo(
    label: 'Sigatoka',
    pathogen: 'Pseudocercospora and related leaf-spot fungi',
    summary:
        'Sigatoka refers to important fungal leaf-spot diseases of banana. Different species and stages produce different patterns; visual screening cannot determine the species.',
    signs: [
      'Small streaks or flecks that can become elongated leaf spots',
      'Lesions may darken and develop yellow areas around them',
      'Severe leaf damage can reduce functional green leaf area',
    ],
    impact:
        'Loss of healthy leaf area can reduce photosynthesis and bunch filling; severe outbreaks can lower yield and affect fruit quality or ripening.',
    actions: [
      'Monitor leaves regularly and remove infected debris following local advice.',
      'Maintain airflow and avoid practices that keep foliage wet for long periods.',
      'Use disease-management recommendations from local agricultural authorities.',
    ],
    imageAsset: 'assets/diseases/sigatoka.jpg',
  ),
];

const _healthyInfo = DiseaseInfo(
  label: 'Healthy',
  pathogen: 'No disease label detected',
  summary:
      'The model classified the submitted leaf image as healthy-looking. This screening result does not guarantee that the plant is free of disease.',
  signs: [
    'No strong visible pattern matching the trained disease classes',
    'Continue checking new and older leaves for changes',
  ],
  impact:
      'No disease impact was identified by this screening result; continue monitoring because a healthy-looking image cannot rule out early or hidden disease.',
  actions: [
    'Keep monitoring plants, especially after wet weather or when nearby plants show symptoms.',
    'Use clean planting material and sanitize tools between plants.',
  ],
  imageAsset: '',
);

DiseaseInfo? diseaseForLabel(String label) {
  if (label.toLowerCase() == 'healthy') return _healthyInfo;
  for (final disease in diseaseCatalog) {
    if (disease.label.toLowerCase() == label.toLowerCase()) return disease;
  }
  return null;
}
