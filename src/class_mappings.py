"""
Metadata and label mappings for Weed and Pest classification models.
Maps raw dataset labels to clean, human-readable common and scientific names.
"""

# MH-Weed16 class label mapping
WEED_METADATA = {
    "0.Kena_(Commplina_benghalensio)": {
        "common_name": "Benghal Dayflower (Kena)",
        "scientific_name": "Commelina benghalensis",
        "marathi_name": "केना (Kena)",
        "type": "Monocot Weed",
        "description": "Perennial weed affecting maize, soybean, and cotton. Highly competitive for soil moisture."
    },
    "1..Lavhala_(Cyperus_Rotundus)": {
        "common_name": "Nut Grass / Purple Nutsedge (Lavhala)",
        "scientific_name": "Cyperus rotundus",
        "marathi_name": "लव्हाळा (Lavhala)",
        "type": "Perennial Sedge",
        "description": "Considered one of the world's worst agricultural weeds. Forms extensive underground tuber networks."
    },
    "2.Lamber_Quarter_plant(Chenopodium )": {
        "common_name": "Lamb's Quarters (Bathua / Chandan Batwa)",
        "scientific_name": "Chenopodium album",
        "marathi_name": "चांदण बटवा / बाथुआ",
        "type": "Broadleaf Weed",
        "description": "Fast-growing annual broadleaf weed common in winter crops like wheat, mustard, and vegetables."
    },
    "3.Little_Mallow(Malva parviflora)": {
        "common_name": "Cheeseweed / Little Mallow",
        "scientific_name": "Malva parviflora",
        "marathi_name": "लहान खिरेंटी",
        "type": "Broadleaf Weed",
        "description": "Annual or biennial weed that invades pastures, orchard floors, and winter crop rows."
    },
    "4.Moti_dudhi(Euphorbia_geneculata_L)": {
        "common_name": "Wild Poinsettia (Moti Dudhi)",
        "scientific_name": "Euphorbia geniculata (heterophylla)",
        "marathi_name": "मोठी दुधी (Moti Dudhi)",
        "type": "Broadleaf Weed",
        "description": "Aggressive annual weed prevalent in soybean and sugarcane with milky latex sap."
    },
    "5.Obscure_morning _glory(Ipomoea obscura)": {
        "common_name": "Obscure Morning Glory",
        "scientific_name": "Ipomoea obscura",
        "marathi_name": "पिवळी भोवरी",
        "type": "Climbing Weed",
        "description": "Vining weed that wraps around crop stalks, hindering mechanized harvesting and blocking sunlight."
    },
    "6.Asian_Pigeonwings_(Clitoria Ternatea)": {
        "common_name": "Asian Pigeonwings / Butterfly Pea (Aparajita)",
        "scientific_name": "Clitoria ternatea",
        "marathi_name": "गोकर्णी / अपराजिता",
        "type": "Leguminous Weed / Vine",
        "description": "Climbing legume found on farm boundaries and field margins."
    },
    "7.Bilayat_(Mexicana_Argemone)": {
        "common_name": "Mexican Prickly Poppy (Bilayat / Satyanashi)",
        "scientific_name": "Argemone mexicana",
        "marathi_name": "विलायती / सत्यानाशी",
        "type": "Broadleaf Spiny Weed",
        "description": "Toxic, spiny annual weed producing yellow sap; dangerous contaminant in mustard seeds."
    },
    "8.Choti_dudhi_(Euphorbia_hirta)": {
        "common_name": "Asthma Plant / Garden Spurge (Choti Dudhi)",
        "scientific_name": "Euphorbia hirta",
        "marathi_name": "छोटी दुधी (Choti Dudhi)",
        "type": "Annual Broadleaf",
        "description": "Low-growing weed common in gardens, turf, and agricultural row crops."
    },
    "9.Digitaria_SP_(Digitaria Sanguinalis )": {
        "common_name": "Crabgrass / Large Crabgrass",
        "scientific_name": "Digitaria sanguinalis",
        "marathi_name": "क्रॅब ग्रास (Digitaria)",
        "type": "Grass Weed",
        "description": "Warm-season grass weed competing severely with maize, pulses, and grain crops."
    },
    "10.Gajar_gavat_(Parthenium hysterophorus)": {
        "common_name": "Parthenium / Congress Grass (Gajar Gavat)",
        "scientific_name": "Parthenium hysterophorus",
        "marathi_name": "गाजर गवत (Gajar Gavat)",
        "type": "Invasive Broadleaf",
        "description": "Notorious invasive weed causing crop yield losses and severe allergic reactions in humans and livestock."
    },
    "11.Graceful_Sandmart_(Euphorbia hypericifolia)": {
        "common_name": "Graceful Sandmat",
        "scientific_name": "Euphorbia hypericifolia",
        "marathi_name": "सँडमॅट दुधी",
        "type": "Broadleaf Weed",
        "description": "Erect annual herb infesting disturbed fields, orchards, and irrigated agricultural lands."
    },
    "12.Sicklepod_(Senna obtusifolia)": {
        "common_name": "Sicklepod / Takla (Senna obtusifolia)",
        "scientific_name": "Senna obtusifolia (Cassia tora)",
        "marathi_name": "टाकळा (Takla)",
        "type": "Leguminous Broadleaf",
        "description": "Vigorous competitor in soybean, cotton, and groundnut fields, producing curved sickle-like pods."
    },
    "13.Harali_(Cynodon_dactylon)": {
        "common_name": "Bermuda Grass / Doob Grass (Harali)",
        "scientific_name": "Cynodon dactylon",
        "marathi_name": "हरळी / दुर्वा (Harali)",
        "type": "Perennial Grass",
        "description": "Extremely hardy perennial creeping grass with deep rhizomes, difficult to eradicate once established."
    },
    "14.Dwarf_cassia_(Chamaecrista pumila)": {
        "common_name": "Dwarf Cassia / Sensitive Partridge Pea",
        "scientific_name": "Chamaecrista pumila",
        "marathi_name": "लहान टाकळा",
        "type": "Low Legume Weed",
        "description": "Prostrate or sub-erect herb found in fallow lands, orchards, and rainfed crop fields."
    },
    "15.Punarnava _(Boerhaavia diffusa)": {
        "common_name": "Spreading Hogweed / Tarvine (Punarnava)",
        "scientific_name": "Boerhaavia diffusa",
        "marathi_name": "पुनर्नवा (Punarnava)",
        "type": "Perennial Herb",
        "description": "Prostrate spreading weed commonly found across dryland farms, borders, and orchards."
    }
}

# IP102 complete 102-class mapping for pest detection/classification
# Note: In IP102, index 0 in the VOC annotation corresponds to 1 in the 1-indexed classes.txt
IP102_CLASS_NAMES = [
    "Rice Leaf Roller",                     # 0
    "Rice Leaf Caterpillar",                # 1
    "Paddy Stem Maggot",                    # 2
    "Asiatic Rice Borer",                   # 3
    "Yellow Rice Borer",                    # 4
    "Rice Gall Midge",                      # 5
    "Rice Stemfly",                         # 6
    "Brown Plant Hopper",                   # 7
    "White Backed Plant Hopper",            # 8
    "Small Brown Plant Hopper",             # 9
    "Rice Water Weevil",                    # 10
    "Rice Leafhopper",                      # 11
    "Grain Spreader Thrips",                # 12
    "Rice Shell Pest",                      # 13
    "Grub (White Grub)",                    # 14
    "Mole Cricket",                         # 15
    "Wireworm",                             # 16
    "White Margined Moth",                  # 17
    "Black Cutworm",                        # 18
    "Large Cutworm",                        # 19
    "Yellow Cutworm",                       # 20
    "Red Spider Mite",                      # 21
    "Corn Borer",                           # 22
    "Army Worm",                            # 23
    "Aphids",                               # 24
    "Potosia Brevitarsis",                  # 25
    "Peach Borer",                          # 26
    "English Grain Aphid",                  # 27
    "Greenbug Aphid",                       # 28
    "Bird Cherry-Oat Aphid",                # 29
    "Wheat Blossom Midge",                  # 30
    "Penthaleus Major (Blue Oat Mite)",     # 31
    "Longlegged Spider Mite",               # 32
    "Wheat Phloeothrips",                   # 33
    "Wheat Sawfly",                         # 34
    "Cerodonta Denticornis",                # 35
    "Beet Fly (Mangold Fly)",               # 36
    "Flea Beetle",                          # 37
    "Cabbage Army Worm",                    # 38
    "Beet Army Worm",                       # 39
    "Beet Spot Fly",                        # 40
    "Meadow Moth",                          # 41
    "Beet Weevil",                          # 42
    "Serica Orientalis Motschulsky",        # 43
    "Alfalfa Weevil",                       # 44
    "Flax Budworm",                         # 45
    "Alfalfa Plant Bug",                    # 46
    "Tarnished Plant Bug",                  # 47
    "Locustoidea (Locust / Grasshopper)",   # 48
    "Lytta Polita",                         # 49
    "Legume Blister Beetle",                # 50
    "Blister Beetle",                       # 51
    "Therioaphis Maculata (Spotted Aphid)", # 52
    "Odontothrips Loti",                    # 53
    "Thrips",                               # 54
    "Alfalfa Seed Chalcid",                 # 55
    "Pieris Canidia (Indian Cabbage White)",# 56
    "Apolygus Lucorum (Green Plant Bug)",   # 57
    "Limacodidae (Slug Moth)",              # 58
    "Viteus Vitifoliae (Grape Phylloxera)", # 59
    "Colomerus Vitis (Grape Blister Mite)", # 60
    "Brevipalpus Lewisi (Citrus Flat Mite)",# 61
    "Oides Decempunctata (Leaf Beetle)",    # 62
    "Polyphagotarsonemus Latus (Broad Mite)",# 63
    "Pseudococcus Comstocki (Mealybug)",    # 64
    "Parathrene Regalis (Clearwing Moth)",  # 65
    "Ampelophaga (Grape Sphinx Moth)",      # 66
    "Lycorma Delicatula (Spotted Lanternfly)", # 67
    "Xylotrechus (Longhorn Beetle)",        # 68
    "Cicadella Viridis (Green Leafhopper)", # 69
    "Miridae (Plant Bug)",                  # 70
    "Trialeurodes Vaporariorum (Whitefly)", # 71
    "Erythroneura Apicalis (Leafhopper)",   # 72
    "Papilio Xuthus (Citrus Swallowtail)",  # 73
    "Panonychus Citri (Citrus Red Mite)",   # 74
    "Phyllocoptes Oleivorus (Rust Mite)",   # 75
    "Icerya Purchasi (Cottony Cushion Scale)",# 76
    "Unaspis Yanonensis (Arrowhead Scale)", # 77
    "Ceroplastes Rubens (Red Wax Scale)",   # 78
    "Chrysomphalus Aonidum (Florida Red Scale)",# 79
    "Parlatoria Zizyphus (Black Scale)",    # 80
    "Nipaecoccus Vastator (Spherical Mealybug)",# 81
    "Aleurocanthus Spiniferus (Spiny Blackfly)",# 82
    "Tetradacus Cirotvor (Chinese Citrus Fly)",# 83
    "Dacus Dorsalis (Oriental Fruit Fly)",  # 84
    "Bactrocera Tsuneonis (Japanese Fruit Fly)",# 85
    "Prodenia Litura (Tobacco Cutworm)",    # 86
    "Adristyrannus",                        # 87
    "Phyllocnistis Citrella (Citrus Leafminer)",# 88
    "Toxoptera Citricidus (Brown Citrus Aphid)",# 89
    "Toxoptera Aurantii (Black Citrus Aphid)",# 90
    "Aphis Citricola (Spirea Aphid)",       # 91
    "Scirtothrips Dorsalis (Chilli Thrips)",# 92
    "Dasineura Sp (Gall Midge)",            # 93
    "Lawana Imitata (Flatid Planthopper)",  # 94
    "Salurnis Marginella",                  # 95
    "Deporaus Marginatus (Mango Leaf-Cutting Weevil)",# 96
    "Chlumetia Transversa (Mango Shoot Borer)",# 97
    "Mango Flat Beak Leafhopper",           # 98
    "Rhytidodera Bowrinii (Mango Stem Borer)",# 99
    "Sternochetus Frigidus (Mango Fruit Weevil)",# 100
    "Cicadellidae (Leafhopper Specie)"      # 101
]


def format_weed_name(raw_name: str) -> dict:
    """Format raw weed folder name into clean metadata."""
    if raw_name in WEED_METADATA:
        return WEED_METADATA[raw_name]
    
    # Fallback formatting if unknown
    cleaned = raw_name.replace("_", " ").replace(".", " ").strip()
    return {
        "common_name": cleaned,
        "scientific_name": raw_name,
        "marathi_name": "तण (Weed)",
        "type": "Agricultural Weed",
        "description": "Weed species detected in agricultural crop field."
    }


def format_pest_name(raw_name: str) -> dict:
    """Format raw pest class name (e.g. class_0) into clean metadata."""
    idx_str = raw_name.replace("class_", "").strip()
    try:
        idx = int(idx_str)
        if 0 <= idx < len(IP102_CLASS_NAMES):
            common = IP102_CLASS_NAMES[idx]
        else:
            common = f"Agricultural Pest (ID {idx})"
    except ValueError:
        idx = -1
        common = raw_name.replace("_", " ").capitalize()

    return {
        "common_name": common,
        "class_code": raw_name,
        "benchmark_id": f"IP102 #{idx}" if idx >= 0 else "Unknown",
        "category": "Agricultural Insect Pest",
        "description": f"Insect pest category from the benchmark agricultural dataset (Index {idx_str})."
    }
