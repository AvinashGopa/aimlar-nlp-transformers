"""SYNTHETIC farmer-query dataset, curated for teaching.
Inspired by Kisan Call Centre (KCC) query CATEGORIES only -- no real KCC records are used.
Some queries are Kannada-English code-mixed (Kannada written in Latin script).
Writes ../data/farmer_queries.csv : query, label, template_id
(template_id lets us test on phrasings the model has never seen)."""
import random, csv, pathlib
random.seed(42)
crops = ["ragi", "paddy", "maize", "tomato", "chilli", "sugarcane", "arecanut", "coconut", "banana",
         "redgram", "groundnut", "cotton", "mango", "brinjal", "onion", "potato", "beans", "jowar"]
places = ["Mandya", "Tumakuru", "Hassan", "Mysuru", "Kolar", "Chitradurga", "Raichur", "Belagavi",
          "Dharwad", "Shivamogga", "Haveri", "Ballari", "Chikkaballapur", "Davanagere"]
pests = ["aphids", "stem borer", "fall armyworm", "whitefly", "thrips", "fruit borer", "mealybug",
         "pink bollworm", "leaf miner", "white grub", "red spider mite", "rhinoceros beetle", "termites"]
diseases = ["blast", "leaf spot", "brown spots", "powdery mildew", "wilt", "root rot", "yellow mosaic",
            "leaf curl", "downy mildew", "bud rot", "late blight", "sheath blight", "rust", "fruit rot"]
ferts = ["urea", "DAP", "potash", "zinc sulphate", "gypsum", "FYM", "vermicompost", "neem cake", "19:19:19", "boron"]
T = {
 "pest": [
  "{pest} attack on my {crop}, what to spray?", "how to control {pest} in {crop}",
  "{crop} nalli {pest} problem ide, enu madbeku?", "insects eating {crop} leaves, small holes everywhere",
  "my {crop} crop has {pest}, which insecticide is safe", "{pest} in {crop} field near {place}, need help",
  "worms inside {crop} stems, plants drying", "best organic method for {pest} in {crop}",
  "{crop} gidakke huLa bandide, yava aushadhi hodibeku", "how many days gap between two sprays for {pest}",
  "pheromone trap for {pest} in {crop} where to get", "{pest} increasing after rain in {crop}, what dose?"],
 "disease": [
  "{crop} leaves showing {disease} after rain, what should I spray?", "{disease} in {crop}, remedy please",
  "my {crop} leaves have {disease}, is it fungus?", "{crop} ele mele {disease} bandide, enu madodu",
  "{crop} plants wilting and dying in patches", "yellowing and curling of {crop} leaves, virus?",
  "which fungicide for {disease} on {crop}", "{disease} spreading fast in {crop} near {place}",
  "black patches on {crop} fruits, rotting", "seed treatment to prevent {disease} in {crop}",
  "{crop} roga control hege, {disease} ide", "white powder on {crop} leaves what to do"],
 "fertilizer": [
  "how much {fert} for one acre of {crop}", "{crop} ge yava gobbara kodbeku", "fertilizer schedule for {crop}",
  "when to apply {fert} to {crop}", "{crop} growth is slow, which nutrient is missing",
  "can I mix {fert} with pesticide for {crop}", "soil test says low nitrogen, dose for {crop}?",
  "{fert} price and dose for {crop} in {place}", "leaves pale green in {crop}, need {fert}?",
  "top dressing for {crop} at flowering", "{crop} ge {fert} eshtu haakabeku acre ge",
  "organic manure recommendation for {crop}"],
 "weather": [
  "will it rain in {place} this week?", "rain forecast for {place} next 5 days", "male yavaga baratte {place} alli",
  "heavy rain expected, should I harvest {crop} now?", "is this a good time to sow {crop} given weather",
  "temperature very high in {place}, effect on {crop}?", "monsoon onset date for {place} this year",
  "cyclone warning, protect {crop} how", "fog and cold nights, will {crop} flowering suffer",
  "dry spell continuing in {place}, what to do for {crop}", "hailstorm alert for {place}?",
  "weather advisory for {crop} sowing in {place}"],
 "market": [
  "today {crop} price in {place} APMC", "{crop} rate eshtu ide {place} market alli", "where to sell {crop} for better price",
  "minimum support price for {crop} this season", "{crop} market price falling, store or sell?",
  "e-NAM registration for selling {crop}", "best mandi near {place} for {crop}", "{crop} bele eshtu ivattu",
  "export demand for {crop} from {place}", "cold storage near {place} for {crop}",
  "contract farming buyers for {crop}", "price trend of {crop} last month in {place}"],
 "scheme": [
  "how to apply for PM-KISAN installment", "crop insurance claim for {crop} damaged by rain",
  "subsidy for drip irrigation in {place}", "Kisan credit card loan for {crop} cultivation",
  "PM-KISAN hana yake bandilla", "soil health card how to get in {place}", "farm pond subsidy application",
  "government scheme for {crop} growers", "Fasal Bima Yojana last date for {crop}",
  "subsidy on tractor for small farmers in {place}", "solar pump scheme eligibility", "bele vime claim hege madodu"],
 "irrigation": [
  "how often to irrigate {crop} in summer", "{crop} ge eshtu dina ge ondu sala neeru kodbeku",
  "drip irrigation spacing for {crop}", "borewell water is salty, can I use for {crop}",
  "water stress symptoms in {crop}", "sprinkler or drip better for {crop} in {place}",
  "how much water does {crop} need per acre", "irrigation at flowering stage of {crop}",
  "water logging in {crop} field after rain, what to do", "mulching to save water in {crop}",
  "fertigation through drip for {crop}", "canal water release date {place} for {crop}"],
}
noise_pre = ["", "", "", "sir ", "namaskara, ", "please help, ", "urgent: ", "hello, "]
noise_post = ["", "", "", " thanks", " pls reply", " sir", " (2 acre)", " in my village"]
rows = []
for lab, tpls in T.items():
    for _ in range(100):
        ti = random.randrange(len(tpls)); t = tpls[ti]
        q = t.format(crop=random.choice(crops), place=random.choice(places), pest=random.choice(pests),
                     disease=random.choice(diseases), fert=random.choice(ferts))
        q = random.choice(noise_pre) + q + random.choice(noise_post)
        if random.random() < 0.15: q = q.lower()
        rows.append((q, lab, f"{lab}_{ti:02d}"))
# label noise / genuinely ambiguous queries (realistic)
amb = [("brown spots on ragi leaves after rain, what should I spray?", "disease", "amb_0"),
       ("rain damaged my paddy, insurance and spray both needed", "scheme", "amb_1"),
       ("leaves yellow, is it nitrogen or virus?", "fertilizer", "amb_2"),
       ("insects increased after heavy rain, forecast more rain?", "pest", "amb_3")]
rows += amb
random.shuffle(rows)
out = pathlib.Path(__file__).resolve().parent.parent / "data" / "farmer_queries.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["query", "label", "template_id"]); w.writerows(rows)
print(len(rows), out)
