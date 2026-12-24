// The server supplies boothLocale before this script on both the booth and phone.
const i18n = (() => {
  const selector = document.getElementById("langSelect");
  const labels = [];
  for (const el of document.querySelectorAll("[data-i18n]")) {
    labels.push([el, null, el.textContent.trim()]);
  }
  for (const attr of ["title", "aria-label", "alt"]) {
    for (const el of document.querySelectorAll(`[${attr}]`)) {
      labels.push([el, attr, el.getAttribute(attr)]);
    }
  }

  function t(message, ...values) {
    const text = document.documentElement.lang === "vi" && Object.hasOwn(boothLocale.vi, message)
      ? boothLocale.vi[message] : message;
    let index = 0;
    return values.length ? text.replace(/\{\}/g, () => values[index++]) : text;
  }

  function apply(language) {
    document.documentElement.lang = language;
    selector.value = language;
    for (const [el, attr, message] of labels) {
      if (attr) el.setAttribute(attr, t(message));
      else el.textContent = t(message);
    }
  }

  apply(boothLocale.language);
  function captureNotice({ countdown, photo_saved }) {
    if (countdown > 0) return t("Photo in {}s", countdown);
    if (photo_saved === true) return t("Photo saved");
    if (photo_saved === false) return t("Could not save the photo to snapshots/");
    return "";
  }

  return { t, apply, selector, captureNotice };
})();
