
const folder = "results/analysis_20261130_220720_635760/";
const maps = {
  patterns: ["income_and_bus_stop_density.png", "Maps of median household income and bus boarding stop density in Philadelphia census tracts.", "All 408 tracts appear on the maps. Gray income areas have no valid income estimate. Sources: SEPTA Spring 2025, ACS 2020–2024 and TIGER/Line 2024."],
  split: ["geographic_split.png", "Geographic training, validation and test groups for 375 Philadelphia census tracts.", "Whole 3 km centroid-grid groups are assigned together: 200 training, 74 validation and 101 test tracts. Gray tracts are excluded. Neighboring groups may fall in different sets; there is no buffer."],
  errors: ["test_residual_map.png", "Test prediction error map for the validation-selected random forest with income.", "Errors for the 101 held-out test tracts. Read the sign convention in the map legend. Errors describe prediction of the existing network; they are not a measure of unmet transit need."]
};
document.querySelectorAll("[data-map]").forEach(button => button.addEventListener("click", () => {
  const [file, alt, caption] = maps[button.dataset.map];
  const image = document.getElementById("map-image");
  image.src = folder + file;
  image.alt = alt;
  document.getElementById("map-caption").textContent = caption;
  document.querySelectorAll("[data-map]").forEach(item => item.setAttribute("aria-pressed", String(item === button)));
}));
