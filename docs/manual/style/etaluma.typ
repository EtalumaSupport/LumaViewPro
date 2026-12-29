// The Etaluma manual look: a sans face throughout, black numbered
// headings, a photo cover with the teal rule, a grey running footer.

#let teal = rgb("#9ACCCC")
#let grey = rgb("#8C8C8C")

#let cover(title, subtitle, version, date) = page(margin: (x: 1in, top: 0.6in, bottom: 0.8in), footer: none)[
  #align(center, image("../images/cover.png", width: 100%))
  #v(1.2em)
  #text(size: 26pt, tracking: 0.04em)[#title]
  #if subtitle != none [#v(-0.4em) #text(size: 13pt)[#subtitle]]
  #v(-0.6em)
  #block(width: 70%, height: 7pt, fill: gradient.linear(teal, white))
  #v(0.8em)
  #text(size: 13pt, tracking: 0.05em)[Version #version]
  #if date != none [#v(-0.2em) #text(size: 11pt)[#date]]
  #v(1fr)
  #grid(columns: (1fr, auto), align: (left + bottom, right + bottom),
    text(size: 9.5pt)[
      For assistance, please email \
      #link("mailto:support@etaluma.com")[#text(fill: blue)[support\@etaluma.com]] \
      #v(0.4em)
      Etaluma, Inc. \
      Carlsbad, California \
      #link("https://www.etaluma.com")[#text(fill: blue)[www.etaluma.com]]
    ],
    image("../images/etaluma-logo.png", width: 2.4in),
  )
]

#let manual(title: none, subtitle: none, date: none, version: "", outline-depth: 2, body) = {
  set document(title: title)
  set text(font: "TeX Gyre Heros", size: 10.5pt, lang: "en")
  set par(justify: false, leading: 0.62em, spacing: 1.1em)
  show link: set text(fill: black)
  // Typst sets raw text at 0.8em of the text around it; 1.15em of that is
  // 0.92em, where the mono face's taller letters match the body's.
  show raw: set text(font: "DejaVu Sans Mono", size: 1.15em)

  set heading(numbering: "1.1")
  // Every heading's number hangs in the left margin, right-aligned, and its
  // title starts at the text's left edge, wrapped lines too: the titles line
  // up with the text they head, and the numbers stand out to the left.
  let hang = 0.8in
  let gap = 0.14in
  let heading-sizes = (17pt, 12pt, 11.5pt)
  let heading-space = ((0pt, 1.2em), (1.6em, 0.8em), (1.4em, 0.7em))
  show heading: it => {
    let i = calc.min(it.level, 3) - 1
    let size = if it.level <= 3 { heading-sizes.at(i) } else { 10.5pt }
    let number = if it.numbering != none { counter(heading).display() }
    if it.level == 1 { pagebreak(weak: true) }
    block(above: heading-space.at(i).at(0), below: heading-space.at(i).at(1), sticky: true,
      pad(left: -hang, text(size: size, weight: "bold",
        grid(columns: (hang - gap, gap, 1fr), align(right, number), [], it.body))))
  }
  // Figures and tables numbered within their chapter (Figure 2.1); captions small and centered.
  set figure(numbering: n => numbering("1.1", counter(heading).get().first(), n))
  show figure.caption: it => text(size: 9pt)[#it.supplement #context it.counter.display(it.numbering): #it.body]
  set figure(gap: 1em)
  show figure: set block(above: 1.5em, below: 1.5em)
  set table(stroke: none, inset: (x: 8pt, y: 5pt))

  set page(paper: "us-letter", margin: (x: 1in, top: 1in, bottom: 1.1in),
    // The footer names the chapter the page is in, for a reader leafing
    // through the printed manual; before the first chapter, the manual.
    footer: context {
      let chapters = query(heading.where(level: 1, outlined: true)).filter(h => h.location().page() <= here().page())
      let name = if chapters.len() == 0 { [LumaViewPro #version Manual] } else {
        let c = chapters.last()
        if c.numbering != none { numbering(c.numbering, ..counter(heading).at(c.location())); h(0.6em) }
        c.body
      }
      text(size: 9pt, fill: grey)[#name #h(1fr) #text(fill: black)[#counter(page).display()]]
    })

  cover(title, subtitle, version, date)

  // Contents: chapters bold with their page, sections indented on a dotted leader.
  show outline.entry.where(level: 1): it => {
    v(0.9em, weak: true)
    strong(link(it.element.location(), it.indented(it.prefix(), [#it.body() #h(1fr) #it.page()])))
  }
  outline(title: text(size: 17pt, weight: "bold")[Contents], depth: outline-depth, indent: 1.4em)

  body
}

// orange-book's filter emits these for parts and appendices.
#let part(title) = heading(level: 1, numbering: none, title)
#let chapter(title) = heading(level: 1, title)
#let appendices(title, hide-parent: false, body) = {
  counter(heading).update(0)
  set heading(numbering: "A.1")
  // An appendix's figures carry its letter (Figure B.1), as its headings do.
  set figure(numbering: n => numbering("A.1", counter(heading).get().first(), n))
  body
}

// The callout, restyled: a teal or amber bar on the left, the title bold.
#let callout(body: [], title: "Callout", background_color: none, icon: none, icon_color: black, body_background_color: white) = block(
  width: 100%, breakable: false, inset: (left: 10pt, y: 6pt), above: 1.2em, below: 1.2em,
  stroke: (left: 3pt + icon_color),
)[
  #if title != none and title != [] { strong(title); linebreak() }
  #body
]
