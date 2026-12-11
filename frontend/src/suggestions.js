// Short, simple prompts in the style the model was fine-tuned on, so it has a
// fair chance to answer them. One card per category keeps every draw varied.
export const SUGGESTION_CATEGORIES = Object.freeze([
  {
    icon: 'spark', color: 'violet',
    prompts: [
      ['Poznaj model', 'Opowiedz o sobie'],
      ['Poznaj model', 'Kim jesteś?'],
      ['Zapytaj o imię', 'Jak masz na imię?'],
      ['Sprawdź możliwości', 'W czym możesz mi pomóc?'],
      ['Człowiek czy maszyna?', 'Jesteś człowiekiem?'],
      ['Zapytaj o emocje', 'Czy masz uczucia?'],
      ['Zapytaj o twórcę', 'Kto Cię stworzył?'],
      ['Zapytaj o pomyłki', 'Czy zdarza Ci się mylić?'],
      ['Zapytaj o internet', 'Masz dostęp do internetu?'],
      ['Zapytaj o dom', 'Gdzie mieszkasz?'],
    ],
  },
  {
    icon: 'globe', color: 'amber',
    prompts: [
      ['Zapytaj o fakt', 'Jaka jest stolica Polski?'],
      ['Zapytaj o fakt', 'Jaka jest stolica Francji?'],
      ['Zapytaj o fakt', 'Jaka jest stolica Hiszpanii?'],
      ['Zapytaj o kalendarz', 'Ile dni ma tydzień?'],
      ['Zapytaj o kalendarz', 'Ile miesięcy ma rok?'],
      ['Zapytaj o czas', 'Ile godzin ma doba?'],
      ['Zapytaj o kosmos', 'Która planeta jest największa?'],
      ['Zapytaj o zwierzęta', 'Jakie zwierzę daje mleko?'],
      ['Zapytaj o zwierzęta', 'Ile nóg ma pies?'],
      ['Zapytaj o przyrodę', 'Jakiego koloru jest trawa?'],
      ['Zapytaj o pory roku', 'Kiedy pada śnieg?'],
      ['Zapytaj o języki', 'Jakim językiem mówi się w Niemczech?'],
    ],
  },
  {
    icon: 'list', color: 'mint',
    prompts: [
      ['Poproś o listę', 'Wymień trzy owoce.'],
      ['Poproś o listę', 'Wymień trzy kolory.'],
      ['Poproś o listę', 'Wymień trzy zwierzęta domowe.'],
      ['Poproś o listę', 'Napisz nazwy trzech warzyw.'],
      ['Przetłumacz słowo', "Przetłumacz 'dog' na polski."],
      ['Przetłumacz słowo', "Jak jest 'jabłko' po angielsku?"],
      ['Znajdź przeciwieństwo', "Podaj przeciwieństwo słowa 'duży'."],
      ['Znajdź przeciwieństwo', "Podaj przeciwieństwo słowa 'zimny'."],
      ['Znajdź synonim', "Podaj inne słowo na 'piękny'."],
      ['Ułóż zdanie', "Ułóż zdanie ze słowem 'kot'."],
      ['Odmień słowo', "Jaka jest liczba mnoga słowa 'dom'?"],
    ],
  },
  {
    icon: 'smile', color: 'rose',
    prompts: [
      ['Pośmiej się', 'Opowiedz mi żart.'],
      ['Pośmiej się', 'Znasz jakiś dowcip?'],
      ['Przywitaj się', 'Cześć, co słychać?'],
      ['Pogadaj chwilę', 'Pogadasz ze mną?'],
      ['Poproś o radę', 'Nudzi mi się, co mogę robić?'],
      ['Poproś o radę', 'Jestem zmęczony po całym dniu.'],
      ['Pochwal się', 'Dostałem dziś piątkę z testu!'],
      ['Pochwal się', 'Zacząłem uczyć się grać na gitarze.'],
      ['Opowiedz o pogodzie', 'Pada deszcz i jest zimno.'],
      ['Porozmawiaj o muzyce', 'Lubię słuchać rocka.'],
    ],
  },
]);

/** One random prompt from every category, in a fixed order of colors. */
export function pickSuggestions(random = Math.random) {
  return SUGGESTION_CATEGORIES.map(({ icon, color, prompts }) => {
    const [title, message] = prompts[Math.floor(random() * prompts.length)];
    return { icon, color, title, message };
  });
}
