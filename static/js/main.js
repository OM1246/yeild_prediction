// main.js
document.addEventListener("DOMContentLoaded", function () {
  const singleForm = document.getElementById("single-form");
  const singleResult = document.getElementById("single-result");
  const csvForm = document.getElementById("csv-form");
  const csvResult = document.getElementById("csv-result");

  singleForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    singleResult.textContent = "Predicting...";

    const formData = new FormData(singleForm);
    const data = {};
    formData.forEach((v, k) => (data[k] = v));

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      });
      const json = await res.json();
      if (res.ok) {
        singleResult.innerHTML = `<strong>Predicted yield:</strong> ${json.prediction_tons_per_hectare} tons/ha`;
      } else {
        singleResult.textContent = "Error: " + (json.error || "Unknown error");
      }
    } catch (err) {
      singleResult.textContent = "Network error: " + err.message;
    }
  });

  csvForm &&
    csvForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      csvResult.textContent = "Uploading & predicting...";
      const formData = new FormData(csvForm);
      try {
        const res = await fetch("/predict_csv", {
          method: "POST",
          body: formData,
        });
        if (!res.ok) {
          const err = await res.json();
          csvResult.textContent = "Error: " + (err.error || "Unknown error");
          return;
        }
        // Receive CSV blob
        const blob = await res.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "predictions.csv";
        a.textContent = "Download predictions.csv";
        csvResult.innerHTML = "";
        csvResult.appendChild(a);
      } catch (err) {
        csvResult.textContent = "Network error: " + err.message;
      }
    });
});
