import re


def display_name(label):
    return re.sub(r"_+", " ", label).strip()


# Keys are normalized model class names. Each entry contains symptoms to check,
# organic care, and treatment considerations.
CARE = {
    "pepper bell bacterial spot": (
        "Look for small, water-soaked or dark spots that may develop yellow borders.",
        "Avoid handling wet pepper plants. Remove infected debris and water at the soil line.",
        "Ask an extension service whether a copper product labeled for pepper bacterial spot is appropriate. Resistance can limit its effectiveness.",
    ),
    "pepper bell healthy": (
        "Check for evenly colored leaves without expanding spots or curling.",
        "Keep soil moisture steady and inspect new pepper growth regularly.",
        "No pesticide is indicated for a healthy-looking pepper leaf.",
    ),
    "potato early blight": (
        "Look for brown spots with concentric rings, often on older leaves.",
        "Remove infected crop debris after harvest and rotate potatoes with non-nightshade crops.",
        "If early blight is confirmed, ask about a fungicide labeled for potatoes and early blight.",
    ),
    "potato late blight": (
        "Check for rapidly expanding, water-soaked brown lesions and possible white growth beneath leaves in humid weather.",
        "Contact a local extension service promptly. Avoid moving suspect foliage or tubers until the disease is confirmed.",
        "Late blight can spread rapidly. Seek local guidance on products labeled for potato late blight and on handling affected plants.",
    ),
    "potato healthy": (
        "Check that foliage is green without spreading lesions or wilting.",
        "Maintain even moisture and hill soil around developing potato tubers.",
        "No pesticide is indicated for a healthy-looking potato leaf.",
    ),
    "tomato bacterial spot": (
        "Look for small dark, greasy-looking spots on leaves and raised spots on fruit.",
        "Water at the base and avoid pruning or handling tomatoes while foliage is wet.",
        "Confirm bacterial spot before considering a labeled copper product. Local resistance may affect results.",
    ),
    "tomato early blight": (
        "Look for concentric brown rings on older leaves, sometimes surrounded by yellow tissue.",
        "Mulch around tomatoes to reduce soil splash and remove badly affected lower leaves.",
        "For confirmed early blight, consult local guidance on fungicides labeled for tomatoes.",
    ),
    "tomato late blight": (
        "Look for fast-growing, dark water-soaked patches and white growth on leaf undersides in humid conditions.",
        "Contact a local extension service promptly and avoid moving suspect plants or cuttings.",
        "Ask about locally recommended products labeled for tomato late blight. Treatment is most useful when guided by early confirmation.",
    ),
    "tomato leaf mold": (
        "Check for yellow patches above and olive-colored fuzzy growth beneath the leaf.",
        "Reduce greenhouse humidity with ventilation and give tomato plants more space.",
        "Confirm leaf mold before choosing a labeled fungicide. Resistant tomato varieties can help in future plantings.",
    ),
    "tomato septoria leaf spot": (
        "Look for many small, round spots with pale centers and tiny dark dots.",
        "Use mulch to limit splashing and remove affected lower leaves as practical.",
        "If Septoria is confirmed, ask about a tomato fungicide labeled for Septoria leaf spot.",
    ),
    "tomato spider mites two spotted spider mite": (
        "Inspect leaf undersides for tiny moving mites, fine webbing and pale stippling.",
        "Check for predatory mites and consider suitable biological controls. Reduce dust around plants.",
        "Confirm live mites before selecting a miticide labeled for tomatoes. Follow the product label.",
    ),
    "tomato target spot": (
        "Look for brown lesions with ring patterns that can enlarge and merge.",
        "Remove infected debris and improve spacing so tomato foliage dries more quickly.",
        "Target spot can resemble early blight. Confirm the cause before selecting a labeled fungicide.",
    ),
    "tomato tomato yellowleaf curl virus": (
        "Look for upward-curled young leaves, yellow margins and stunted growth. Check for whiteflies.",
        "Separate suspect plants and monitor for whiteflies using yellow sticky cards.",
        "There is no pesticide cure for this virus. Seek local advice on managing whitefly vectors.",
    ),
    "tomato tomato mosaic virus": (
        "Look for alternating light and dark green patches, distorted leaves or stunted growth.",
        "Avoid handling other plants after touching suspect tomatoes. Clean tools and seek confirmation.",
        "No pesticide cures tomato mosaic virus. Ask a local extension service about handling confirmed plants.",
    ),
    "tomato healthy": (
        "Check for uniform green growth without spreading spots, webbing or curling.",
        "Water at the base and support tomato plants to keep foliage off the soil.",
        "No pesticide is indicated for a healthy-looking tomato leaf.",
    ),
}


def get_recommendations(label):
    key = display_name(label).lower()
    symptoms, organic, pesticide = CARE.get(key, (
        "No guidance is available for this class.",
        "Ask a local extension service to help identify the symptoms.",
        "Confirm the cause before choosing any treatment.",
    ))
    return {"symptoms": symptoms, "organic": organic, "pesticide": pesticide}
