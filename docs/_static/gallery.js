// Filter the tutorial gallery by level or topic. The active filter is kept in the
// URL hash (#level:beginner, #tag:encoders) so a filtered gallery can be linked.
document.addEventListener("DOMContentLoaded", () => {
  const gallery = document.querySelector(".hn-gallery");
  if (!gallery) return;
  const buttons = gallery.querySelectorAll(".hn-filter");
  const cards = gallery.querySelectorAll(".hn-tut-card");
  const empty = gallery.querySelector(".hn-gallery__empty");

  const apply = (filter) => {
    if (![...buttons].some((b) => b.dataset.filter === filter)) filter = "all";
    let shown = 0;
    cards.forEach((card) => {
      const [kind, value] = filter.split(":");
      const match =
        filter === "all" ||
        (kind === "level" && card.dataset.level === value) ||
        (kind === "tag" && card.dataset.tags.split(" ").includes(value));
      card.hidden = !match;
      if (match) shown += 1;
    });
    buttons.forEach((b) => b.classList.toggle("is-active", b.dataset.filter === filter));
    empty.hidden = shown > 0;
  };

  buttons.forEach((button) =>
    button.addEventListener("click", () => {
      const filter = button.dataset.filter;
      history.replaceState(null, "", filter === "all" ? location.pathname : `#${filter}`);
      apply(filter);
    }),
  );
  apply(decodeURIComponent(location.hash.slice(1)) || "all");
});
