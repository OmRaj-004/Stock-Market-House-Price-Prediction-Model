/**
 * Pure Vanilla JS API client for the Flask prediction backend.
 */
const ApiClient = (() => {
  async function requestJson(url, options = {}) {
    const response = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.error || `Request failed (${response.status})`);
    }
    return data;
  }

  return {
    health: () => requestJson("api/health"),
    metadata: () => requestJson("api/metadata"),
    predictHouse: (payload) =>
      requestJson("api/predict/house", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    predictStock: (payload) =>
      requestJson("api/predict/stock", {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    retrain: () =>
      requestJson("api/retrain", {
        method: "POST",
      }),
  };
})();
