#Marcelo D. Polêto - mdpoleto[at]ufv.br
#Dec 2026

"""
Brazilian literature quotes for TUPÃ.

A collection of 100 quotes from Brazilian authors, translated into English.
Each entry is a single string formatted as:

    "English quote" — Author Name

When an official published English translation exists, it is used.
Otherwise, a faithful literal translation is provided.

Usage:
    from tupa2.lib.quotes import QUOTES
    import random
    print(random.choice(QUOTES))
"""

QUOTES = [
    # ---------------------------------------------------------------
    # Machado de Assis
    # ---------------------------------------------------------------
    '"To the worm that first gnawed at the cold flesh of my cadaver I dedicate, with fond remembrance, these Posthumous Memoirs." — Machado de Assis',
    '"I had no children, I did not transmit to any creature the legacy of our misery." — Machado de Assis',
    '"Every season of life is an edition that corrects the one before, and which will also be corrected itself, until the definitive edition, which the publisher gives to the worms for free." — Machado de Assis',
    '"Life is an enormous lottery: the prizes are few, the failures innumerable." — Machado de Assis',
    '"Love is duplicated selfishness." — Machado de Assis',
    '"To the victor, the potatoes!" — Machado de Assis',
    '"Man is a thinking erratum." — Machado de Assis',
    '"The worst philosophy is that of the whiner who lies down on the riverbank to lament the river\'s ceaseless flow." — Machado de Assis',
    '"When one cannot find the way to the heart, one takes the way to the door." — Machado de Assis',
    '"Each century changes its dances as it changes its ideas." — Machado de Assis',

    # ---------------------------------------------------------------
    # Clarice Lispector
    # ---------------------------------------------------------------
    '"Freedom is not enough. What I desire still has no name." — Clarice Lispector',
    '"I write as if to save somebody\'s life. Probably my own." — Clarice Lispector',
    '"Let no one be fooled: simplicity is only achieved through very hard work." — Clarice Lispector',
    '"I don\'t want the terrible limitation of those who live only from what can make sense. Not I: I want an invented truth." — Clarice Lispector',
    '"I want the unknown and the renewal of each day. I fear growing old in what is fixed, in what is already achieved; I always want what escapes me." — Clarice Lispector',
    '"Yes, my strength lies in solitude. I am not afraid of storms or of great loose gales, for I too am the darkness of the night." — Clarice Lispector',
    '"The greatest obstacle to my moving forward: myself. I have been the greatest difficulty in my own path." — Clarice Lispector',
    '"I am every infernal piece of myself." — Clarice Lispector',
    '"Life is made of instants." — Clarice Lispector',
    '"I write as if to save somebody\'s life. Probably my own life." — Clarice Lispector',

    # ---------------------------------------------------------------
    # Guimarães Rosa
    # ---------------------------------------------------------------
    '"The most important and beautiful thing in the world is this: that people are not always the same, they have not yet been finished — but that they are always changing." — Guimarães Rosa',
    '"The flow of life wraps everything, life is like this: it warms up and cools down, it tightens and then loosens, it calms down and then grows restless. What it wants from us is courage." — Guimarães Rosa',
    '"Living is very dangerous." — Guimarães Rosa',
    '"The sertão is the size of the world." — Guimarães Rosa',
    '"A master is not one who always teaches, but one who suddenly learns." — Guimarães Rosa',
    '"I almost know nothing at all. But I suspect a great many things." — Guimarães Rosa',
    '"Language and life are one and the same thing." — Guimarães Rosa',
    '"Every day is a day. And time was smoothed out." — Guimarães Rosa',
    '"Good or evil lies in the one who does it." — Guimarães Rosa',
    '"But freedom — I bet — is still only the joy of a poor little path, inside the iron of great prisons." — Guimarães Rosa',

    # ---------------------------------------------------------------
    # Carlos Drummond de Andrade
    # ---------------------------------------------------------------
    '"In the middle of the road there was a stone / there was a stone in the middle of the road." — Carlos Drummond de Andrade',
    '"My verse is my consolation. My verse is my cachaça." — Carlos Drummond de Andrade',
    '"No one is equal to anyone. Every human being is an odd stranger." — Carlos Drummond de Andrade',
    '"But the things that end / far more than beautiful / these will remain." — Carlos Drummond de Andrade',
    '"And now, José? / The party is over, / the light has gone out, / the people have vanished." — Carlos Drummond de Andrade',
    '"I did not love even myself enough, though close. I loved no one." — Carlos Drummond de Andrade',
    '"The earth keeps dying always, / and life, if it persists, / passes out of step." — Carlos Drummond de Andrade',
    '"To be happy without reason is the most authentic form of happiness." — Carlos Drummond de Andrade',
    '"Love is great and fits in this window over the sea." — Carlos Drummond de Andrade',
    '"There are many ways of saying no." — Carlos Drummond de Andrade',

    # ---------------------------------------------------------------
    # Cecília Meireles
    # ---------------------------------------------------------------
    '"I sing because the moment exists and my life is complete. I am neither happy nor sad: I am a poet." — Cecília Meireles',
    '"Freedom, that word that human dream feeds, that no one can explain and no one fails to understand." — Cecília Meireles',
    '"I did not have this face of today, so calm, so sad, so thin." — Cecília Meireles',
    '"Either you have rain or you don\'t have sun, either you have sun or you don\'t have rain!" — Cecília Meireles',
    '"I learned from the springs to let myself be cut and to return always whole." — Cecília Meireles',
    '"There are people who speak to us and we don\'t even listen, there are people who wound us and don\'t even leave scars, but there are people who simply appear in our lives and mark us forever." — Cecília Meireles',
    '"Thought is sad; love, insufficient; and I always want more than what comes in miracles." — Cecília Meireles',
    '"Between clouds, hills and torrent, an anguish of love made the desert vastness tremble before me." — Cecília Meireles',
    '"I did not win every time I fought, but I lost every time I stopped fighting." — Cecília Meireles',
    '"If you made a mistake, apologize." — Cecília Meireles',

    # ---------------------------------------------------------------
    # Jorge Amado
    # ---------------------------------------------------------------
    '"Eternal love does not exist. Even the strongest passion has its lifetime. Its day comes, it ends, another love is born. That is precisely why love is eternal: because it renews itself." — Jorge Amado',
    '"We possess no greater and more inalienable right than the right to dream. The only one that no dictator can reduce or exterminate." — Jorge Amado',
    '"In life only love and friendship matter. Everything else is worthless, it is all presumption, it is not worth it." — Jorge Amado',
    '"My Bahia is not the Bahia of the rich, it is the Bahia of the dispossessed." — Jorge Amado',
    '"Poetry is not always in verses; sometimes it is in the heart. And it is so vast that it cannot fit into words." — Jorge Amado',
    '"If living is not easy, living together is a permanent challenge." — Jorge Amado',
    '"Everything that is good, everything that is bad, also ends up ending." — Jorge Amado',
    '"Even without knowing it was love, they felt it was good." — Jorge Amado',
    '"Luck accompanies me, I have a body closed to envy, intrigue does not tie my feet, I am immune to the evil eye." — Jorge Amado',
    '"That tranquil decency cost her effort, that calm face — nervous, in the tiredness of a badly slept night." — Jorge Amado',

    # ---------------------------------------------------------------
    # Érico Veríssimo
    # ---------------------------------------------------------------
    '"The world is not bad, it is just poorly frequented." — Érico Veríssimo',
    '"When we think we have all the answers, life comes along and changes all the questions." — Érico Veríssimo',
    '"You only know how far you can go once you have already been there." — Érico Veríssimo',
    '"Does life in itself not justify the trouble of living?" — Érico Veríssimo',
    '"We are never free from the danger of seeing words used not as a means of communication between the author and the reader, but as pieces of a hermetic esoteric game and therefore an end in themselves." — Érico Veríssimo',
    '"The novel must be a hymn... not a hymn... it must be an exaltation of courage, of the spirit of comradeship." — Érico Veríssimo',
    '"The reader must be surprised by the frankness with which I sometimes unfavorably criticize my own books." — Érico Veríssimo',
    '"I wrote with warm enthusiasm what today I criticize with a cool head." — Érico Veríssimo',
    '"Life is well worth living." — Érico Veríssimo',
    '"When the winds of change blow, some people raise barriers, others build windmills." — Érico Veríssimo',

    # ---------------------------------------------------------------
    # Graciliano Ramos
    # ---------------------------------------------------------------
    '"The word was not made to adorn, to shine like false gold. The word was made to say." — Graciliano Ramos',
    '"I could never step outside myself. I can only write what I am." — Graciliano Ramos',
    '"You are a beast, Fabiano." — Graciliano Ramos',
    '"Yes sir, a beast, capable of overcoming difficulties." — Graciliano Ramos',
    '"Fortunately pain will always exist, our old friend." — Graciliano Ramos',
    '"If he learned anything, he would need to learn more, and he would never be satisfied." — Graciliano Ramos',
    '"He had a coarse heart, he wanted to hold someone responsible for his misfortune." — Graciliano Ramos',
    '"I learned that Madalena was too good, but I did not learn everything at once. She revealed herself little by little, and never entirely." — Graciliano Ramos',
    '"When the crickets sing, I sit here at the dining room table, drink coffee, light my pipe." — Graciliano Ramos',
    '"If I wrote the way I speak, no one would read me." — Graciliano Ramos',

    # ---------------------------------------------------------------
    # Conceição Evaristo
    # ---------------------------------------------------------------
    '"What matters is not being the first man or the first woman, what matters is opening paths." — Conceição Evaristo',
    '"And we ask that stray bullets lose their way to us and do not make our bodies, our children, their target." — Conceição Evaristo',
    '"I know that not dying is not always living." — Conceição Evaristo',
    '"Every time you place a subject in a place of exception, you disconnect them from their place of origin." — Conceição Evaristo',

    # ---------------------------------------------------------------
    # Adélia Prado
    # ---------------------------------------------------------------
    '"I have no time for anything else, being happy consumes me greatly." — Adélia Prado',
    '"What memory loves becomes eternal." — Adélia Prado',
    '"Now and then God takes poetry away from me. I look at a stone, I see just a stone." — Adélia Prado',
    '"Beauty is not a luxury. It is a necessity!" — Adélia Prado',
    '"The finest thing in the world is feeling." — Adélia Prado',
    '"The butterfly at rest is either God or nothing." — Adélia Prado',
    '"Love, for me, is being able to allow the one I love to exist as such, as themselves." — Adélia Prado',

    # ---------------------------------------------------------------
    # Mario Quintana
    # ---------------------------------------------------------------
    '"Friendship is a love that never dies." — Mario Quintana',
    '"Longing is what makes things stop in time." — Mario Quintana',
    '"Laziness is the mother of progress. If man were not too lazy to walk, he would not have invented the wheel." — Mario Quintana',
    '"To love is to move the house of the soul." — Mario Quintana',
    '"The art of living is simply the art of living together... simply, did I say? But how difficult it is!" — Mario Quintana',
    '"The right answer does not matter at all: what matters is that the questions be right." — Mario Quintana',
    '"To be born is a possibility, to live is a risk, and to grow old is a privilege." — Mario Quintana',
    '"There are two kinds of bores: the bores proper and friends, who are our favorite bores." — Mario Quintana',
]