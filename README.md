# Weather and food search interest in Vietnam

An exploratory pipeline that tests (1) whether an LLM can estimate the nutrient
content of Vietnamese dishes, (2) whether these estimates form coherent dish
clusters, and (3) whether monthly weather is associated with search interest in
those clusters.

## Research questions and hypotheses

**H1 – LLM nutrient estimates.** Gemini Flash 3.5's nutrient estimates agree more
closely with USDA values than with Viện Dinh Dưỡng (VDD) values, reflecting larger
errors for local dishes.

**H2 – Dish clusters.** Dish profiles separate into coherent clusters, for example
warm, liquid dishes versus cold, light ones.

**H3 – Weather and search interest (exploratory).** In wetter or cooler months than
usual, search interest shifts toward "warm" clusters relative to other dishes in the
same city and month.

## Pipeline

| Step | Description |
|---|---|
| 1 | Generate the candidate dish list with an LLM prompt, weighted by age group for representativeness |
| 2 | Collect published nutrient values (USDA, VDD) as reference data |
| 3 | Estimate dish features with the LLM and validate them against the reference data (H1) |
| 4 | Cluster dishes by their features with k-means (H2) |
| 5 | Collect monthly weather (Open-Meteo) and search interest (Google Trends) |
| 6 | Estimate how weather anomalies relate to search interest by cluster and dish (H3) |

## Data sources

- Gemini Flash 3.5 (dish list and feature estimates)
- National Institute of Nutrition of Vietnam (Viện Dinh Dưỡng, VDD)
- USDA FoodData Central
- Open-Meteo historical weather
- Google Trends

No platform order data (e.g. food delivery apps) is used.

## Key decisions

- **Age-weighted dish list.** In a trial prompt with Qwen 3.5, an unweighted list
  favored traditional dishes and underrepresented dishes common in younger people's
  daily diets. Weighting by age group reduces this bias.
- **Heavy rain defined as ≥ 10 mm per day.** This follows the standard "heavy
  precipitation day" index ([ETCCDI R10mm](https://etccdi.pacificclimate.org/list_27_indices.shtml)).
  In hot, humid cities, light rain can make conditions stuffier, while heavier rain
  is more likely to cool ([Huang, Wang & Chen, 2024](https://doi.org/10.1080/10106049.2024.2306276);
  [Acero et al., 2024](https://doi.org/10.1016/j.uclim.2024.102051)).
- **Weather anomalies instead of raw values.** Each month is compared with the usual
  conditions for that calendar month in that city. This asks whether a month was
  wetter or hotter *than usual*, which separates weather from seasonal patterns such
  as fruit harvests. Comparing a rainy September with a dry March would mostly
  compare seasons.
- **2020–2021 excluded.** Vietnam's four COVID-19 waves brought nationwide
  distancing in 2020 and strict regional lockdowns in 2021, which changed food
  access and eating habits ([Pham et al., 2020](https://doi.org/10.3389/fnut.2020.581043);
  [Do & Nguyen, 2022](https://so03.tci-thaijo.org/index.php/mekongjournal/article/view/255958)).
  Restrictions were lifted under [Resolution 128/NQ-CP](https://english.luatvietnam.vn/resolution-no-128-nq-cp-promulgating-the-interim-regulation-on-safe-and-flexible-adaptation-and-effective-c-210876-doc1.html) (October 2021).
- **Tết (Lunar New Year).** Tết moves between January and February and changes food
  demand for about two weeks. Each dish gets its own Tết effect, based on the share
  of each month's days within ±7 days of Tết.
- **Search category and sparse series.** Many fruit names are single words with
  other meanings: "táo" (apple) also matches "táo quân" (the Kitchen Gods, a Tết
  tradition), and "bưởi" (pomelo) matches "dầu gội bưởi" (pomelo shampoo). Searches
  are therefore restricted to the Food & Drink category, with general search used
  only when category data is too sparse. Series with more than 30% zero months are
  excluded from the analysis.

## Limitations

- **The dish list is not fully reproducible.** Even at temperature 0, reruns of the
  Gemini prompt differed by about 30% of dishes (see `rerun_1`, `rerun_2`). The
  committed file `data/01_dish_candidates.csv` is the fixed input for all later
  steps.
- **Search interest is a proxy.** It reflects interest or intention, not actual
  consumption or orders.
- **H3 is exploratory.** The analysis design was set before the demand data were
  analyzed, but the test was not preregistered, and many cluster and dish
  comparisons were made. Effects are small and should be read as suggestive.
- **Rain effects may not be thermal.** Rain does not reliably cool hot, humid cities
  ([Morakinyo et al., 2019](https://doi.org/10.1007/s00484-018-1634-z)). An association between rain and soup interest may reflect
  behavior, such as staying indoors or ordering delivery, rather than body
  temperature. Air conditioning may also weaken any heat effect.
- **Serving temperature is coded once per dish.** Some drinks are served hot in
  Hà Nội and iced in Ho Chi Minh City.
- **Google Trends changed its data collection in January 2022.** Level changes are
  absorbed by the model, but the sample of searches may also have changed.
- **No experimental element.** The design cannot separate physiology from habit or
  culture. A stronger test would track individuals' food choices against
  hour-by-hour weather, for example through consumption diaries.

## References

- Acero, J. A., Kestel, P., Dang, H. T., & Norford, L. K. (2024). Impact of rainfall on air temperature, humidity and thermal comfort in tropical urban parks. *Urban Climate*, 56, 102051. https://doi.org/10.1016/j.uclim.2024.102051
- Do, & Nguyen (2022). Food Issues in the Context of the COVID-19 Pandemic: A Study of Ho Chi Minh City, Vietnam. *Journal of Mekong Societies*. https://so03.tci-thaijo.org/index.php/mekongjournal/article/view/255958
- ETCCDI (Expert Team on Climate Change Detection and Indices). Definitions of the 27 core indices. https://etccdi.pacificclimate.org/list_27_indices.shtml
- Government of Vietnam (2021). Resolution 128/NQ-CP on the interim regulation on safe and flexible adaptation to and effective control of COVID-19. https://english.luatvietnam.vn/resolution-no-128-nq-cp-promulgating-the-interim-regulation-on-safe-and-flexible-adaptation-and-effective-c-210876-doc1.html
- Huang, C.-H., Wang, C.-H., & Chen, S.-H. (2024). Quantifying influence of rainfall events on outdoor thermal comfort in subtropical dense urban areas. *Geocarto International*, 39(1), 2306276. https://doi.org/10.1080/10106049.2024.2306276
- Morakinyo, T. E., Ogungbenro, S. B., Abolude, A. T., & Akinsanola, A. A. (2019). Quantifying the effect of rain events on outdoor thermal comfort in a high-density city, Hong Kong. *International Journal of Biometeorology*, 63, 19–27. https://doi.org/10.1007/s00484-018-1634-z
- Pham, et al. (2020). Healthy Dietary Intake Behavior Potentially Modifies the Negative Effect of COVID-19 Lockdown on Depression: A Hospital and Health Center Survey. *Frontiers in Nutrition*, 7, 581043. https://doi.org/10.3389/fnut.2020.581043