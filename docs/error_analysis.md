# EdgeLM-100M error analysis (Phase 8)

Rendered by `scripts/render_eval_reports.py` from `benchmarks/results/eval_100m.json`, `generations_100m.json` and `experiments/error_analysis/tags.json`.

## Tagged generations

60 sampled generations (temperature 0.8, top-k 40, top-p 0.95): seed 0 for all 50 prompts, then seed 1 for the first 10 prompts. Tagger: Claude Opus 5.5 drafted the tags. OpenAI Codex reviewed all 60 prompts and full continuations and revised the tags on 2026-12-26 (AI review). A contradiction requires a conflict with an established fact. A continuation that abandons the central premise for an unrelated plot counts as ignoring the prompt. Verified by the project owner on 2026-12-26 (all 60 samples, the examples per category and the loss plot). A sample can have several tags or none. `no_eos_abrupt_end` is required whenever generation hit the token limit (checked).

| Category | Definition | Samples | Share |
|---|---|---|---|
| `name_inconsistency` | Name or entity inconsistency: a character's name, kind or role changes. | 8 | 13% |
| `repetition_loop` | Repetition loop: a phrase or sentence repeats beyond what the story needs. | 5 | 8% |
| `logical_contradiction` | Logical contradiction: an event contradicts an earlier fact. | 9 | 15% |
| `grammar_error` | Grammar error: an ungrammatical sentence (agreement, missing words, etc.). | 3 | 5% |
| `no_eos_abrupt_end` | No EOS or abrupt end: the 300-token limit was hit, or the story stops mid-thought. | 6 | 10% |
| `prompt_ignored` | Prompt ignored: the continuation does not follow from the prompt. | 3 | 5% |
| (none) | No error found | 34 | 57% |

### `name_inconsistency`

- **h03/s0**: prompt "The old dog Rufus could not run fast anymore, but he still loved the park."
  - Note: The girl reports a broken stick. Her mother accuses Rufus of breaking a boy's ball. The text cuts off after 'Rufus' at 300 tokens.
  - Text (300 tokens, EOS no): He liked to chase balls and sticks and play with the kids. Sometimes, he met other dogs who were friendly and wagged their tails. He was happy. One day, Rufus saw a little girl in the park. She was playing with a ball and a stick. She looked happy too. Rufus wanted to play with her, so he ran towards her. He barked and jumped and tried to catch the ball and the stick. The little girl was scared of Rufus. She screamed and ran away. She dropped her stick and ran to her mom. She hugged her mom a...
- **h10/s0**: prompt "Anna and her friend Kim built a fort out of pillows and blankets."
  - Note: A third girl 'Jen' replaces Anna, then 'Jen and Kim got out of the fort'.
  - Text (170 tokens, EOS yes): They made it nice and cozy inside. "Let's go inside!" said Jen. "Yes!" said Kim. Anna and Kim ran into the fort. It was so cozy inside. "Can we stay here for a while?" asked Anna. "Yes, of course!" said Kim. The two girls sat around a table and ate pretend snacks. They had lots of fun. Suddenly, they heard a loud noise outside. It was Jen's dad. He was in his car. "Oh no!" said Jen. "What are they doing?" "They are driving away," said Jen's dad. "We have to go back." Jen and Kim got out of th...
- **h15/s0**: prompt "Deep in the sea, a tiny fish was afraid of the dark water below."
  - Note: The fish's name changes from Debby to Deep. The mother's sentence starts with the malformed phrase 'D deep into the ocean'.
  - Text (169 tokens, EOS yes): She was so small that she could fit through the tiny cracks and openings of the coral. She was in a dark part of the ocean and she was trying to stay away. Suddenly, she heard a voice calling to her. It was her mom, who said, "Debby, come and see what I found!" Deep down she saw a bright shining star twinkling above. It was so beautiful. Her mom said, "D deep into the ocean can be your special place, so don't worry, I'll be there to look after you." Deep smiled and swam closer to the star. It...

### `repetition_loop`

- **h20/s0**: prompt "When the snow fell, Max ran outside to make the biggest snowman ever."
  - Note: The narration uses Max for both the child and his dog, obscuring who speaks. 'Max was a loyal dog' repeats verbatim one sentence later. The text cuts off at 300 tokens.
  - Text (300 tokens, EOS no): He wanted to give him a nose, a hat and a scarf. He rolled a big ball for the body, a smaller one for the head, a carrot for the nose and two rocks for the eyes. He was very proud of his snowman. But then he saw a big, scary dog coming towards him. The dog had sharp teeth and a loud bark. It looked angry and hungry. Max was afraid of the dog. He ran to the door and tried to open it, but it was locked. The dog was getting closer and closer. "Help! Help!" Max cried. He looked around for his mom...
- **v12/s0**: prompt "Once upon a time, there was an alert little girl named Lizzie."
  - Note: The narrator says Lizzie 'wanted to go home' immediately before she cries 'I don't want to go home!' Her mother repeats 'We have to go now' twice in succession.
  - Text (274 tokens, EOS yes): She was so excited to go to the park with her family. She put on her favourite dress and ran to the door. But before she could get there, her mom said, "Lizzie, wait until we get to the park. We'll get there quickly and then you can come back and play!" So Lizzie and her family went to the park, but it was already getting dark. Lizzie got a bit scared and wanted to go home. She started to cry and said, "Mom, I don't want to go home! Please can we stay a bit longer?" Her mom said, "No, Lizzie....
- **v18/s0**: prompt "Once upon a time, there was a bright red tomato."
  - Note: 'adventure' phrases repeat ('went on their adventure', 'on their adventure') well beyond need.
  - Text (193 tokens, EOS yes): It lived in a big garden with many other tomatoes. They all liked to play and laugh together. One day, the bright red tomato decided to go on an adventure. It rolled and rolled, looking for something fun to do. The tomato met a butterfly and asked, "Do you want to come with me on an adventure?" The butterfly said, "Yes, I would love to go with you!" So, the bright red tomato and the butterfly went on their adventure together. They played in the sun and had lots of fun. They laughed and talked...

### `logical_contradiction`

- **h06/s0**: prompt "Grandma gave Leo a seed and told him to plant it by the window."
  - Note: After the seed sprouts and dies, Leo 'forgot all about the seed and went back to planting the seed' in the same sentence.
  - Text (226 tokens, EOS yes): Every day, Leo watered it and waited for it to grow. He wanted to see what kind of plant it would be. One morning, Leo woke up early and ran to the window. He saw a small green sprout poking out of the dirt. He was so excited he jumped and shouted, "Look, Grandma! It's growing!" Grandma smiled and said, "Yes, it is. Now go outside and take it with you." So, Leo grabbed the seed and ran outside. He was so excited he couldn't stop smiling. He dug a hole and planted the seed in it. But when it w...
- **h13/s0**: prompt "Every night, Tim's toy robot came to life when the lights went off."
  - Note: The robot is already alive and speaking to Tim. The next exchange treats it as lifeless and the fairy brings it to life again.
  - Text (149 tokens, EOS yes): Tim loved his robot very much. But one night, the robot had a terrible secret. It could not go back to its old home. "Sit, Tim," the robot said. "I want to go home." Tim was sad, but he sat down. Just then, a magic fairy appeared. She saw Tim's sad face and asked, "Why are you sad, Tim?" "My robot is not moving," Tim said. The fairy waved her wand, and the robot came to life! It was not terrible anymore. Tim and the robot played and laughed all night. The robot was so happy, and so was Tim. T...
- **v06/s0**: prompt "One day, a little boy named Tim found a book."
  - Note: Mom is 'too old to read', then they read the book together.
  - Text (163 tokens, EOS yes): The book was big and old. Tim thought the book was fun. He wanted to read the book, but he was too small to hold it. Tim asked his mom, "Can you read this book to me?" His mom said, "I am sorry, Tim. I am too old to read. But we can read it together." So, Tim and his mom sat down and read the book. They read about a cat and a dog who were friends. The cat and dog helped each other find food. They were happy. When they finished the book, Tim said, "I want to read more books!" His mom smiled an...

### `grammar_error`

- **h15/s0**: prompt "Deep in the sea, a tiny fish was afraid of the dark water below."
  - Note: The fish's name changes from Debby to Deep. The mother's sentence starts with the malformed phrase 'D deep into the ocean'.
  - Text (169 tokens, EOS yes): She was so small that she could fit through the tiny cracks and openings of the coral. She was in a dark part of the ocean and she was trying to stay away. Suddenly, she heard a voice calling to her. It was her mom, who said, "Debby, come and see what I found!" Deep down she saw a bright shining star twinkling above. It was so beautiful. Her mom said, "D deep into the ocean can be your special place, so don't worry, I'll be there to look after you." Deep smiled and swam closer to the star. It...
- **v17/s0**: prompt "Once upon a time there was an enormous zoo."
  - Note: The elephant 'decided to lay down' and says 'I was just laying here'. Standard English uses 'lie down' and 'lying here' for reclining.
  - Text (148 tokens, EOS yes): A big elephant lived inside the zoo and was very happy there. One day the elephant decided to go for a walk and explore the zoo. He found a beautiful place with a grassy patch. He decided to lay down in the grass and rest. Suddenly he heard a voice say, "What are you doing here?" The elephant was startled and looked up. He saw a little girl standing near him. The elephant said, "I was just laying here, it's so nice and cool." The little girl smiled and said, "Well, you can stay here for a whi...
- **v20/s0**: prompt "Once upon a time, there was a big gray elephant named Ella."
  - Note: A comma alone joins two independent clauses in 'Ella and her friends didn't mind, they let Max stay and play.'
  - Text (175 tokens, EOS yes): Ella lived in a jungle with many other animals. One day, Ella wanted to create something new for her friends to play with. She thought and thought, and then she had a great idea. Ella decided to create a big, fun playground for all her friends to enjoy. She used sticks, leaves, and mud to build it. All her friends came to play and had so much fun! They played on the swings, slides, and even a seesaw. But then, something unexpected happened. A little monkey named Max came to play too! Max love...

### `no_eos_abrupt_end`

- **h03/s0**: prompt "The old dog Rufus could not run fast anymore, but he still loved the park."
  - Note: The girl reports a broken stick. Her mother accuses Rufus of breaking a boy's ball. The text cuts off after 'Rufus' at 300 tokens.
  - Text (300 tokens, EOS no): He liked to chase balls and sticks and play with the kids. Sometimes, he met other dogs who were friendly and wagged their tails. He was happy. One day, Rufus saw a little girl in the park. She was playing with a ball and a stick. She looked happy too. Rufus wanted to play with her, so he ran towards her. He barked and jumped and tried to catch the ball and the stick. The little girl was scared of Rufus. She screamed and ran away. She dropped her stick and ran to her mom. She hugged her mom a...
- **h18/s0**: prompt "Ella saw a sad bird with a hurt wing sitting on the fence."
  - Note: The only bird becomes both the subject and a separate target in 'It pecked the bird's head'. The text cuts off at 'I am proud' at 300 tokens.
  - Text (300 tokens, EOS no): She asked her mom what happened. Her mom said, "The bird's wing is hurt, but it will heal soon. Then you can go and play with her again." Ella felt sorry for the bird and wanted to help. She asked, "Mommy, can we help the bird?" Her mom said, "Yes, we can. We can give it some food and water and a soft bed. The bird will get better soon." Ella was happy. She said, "I want to be helpful. I want the bird to be happy too." Her mom said, "You are very kind, Ella. You can be like the bird. You can...
- **h20/s0**: prompt "When the snow fell, Max ran outside to make the biggest snowman ever."
  - Note: The narration uses Max for both the child and his dog, obscuring who speaks. 'Max was a loyal dog' repeats verbatim one sentence later. The text cuts off at 300 tokens.
  - Text (300 tokens, EOS no): He wanted to give him a nose, a hat and a scarf. He rolled a big ball for the body, a smaller one for the head, a carrot for the nose and two rocks for the eyes. He was very proud of his snowman. But then he saw a big, scary dog coming towards him. The dog had sharp teeth and a loud bark. It looked angry and hungry. Max was afraid of the dog. He ran to the door and tried to open it, but it was locked. The dog was getting closer and closer. "Help! Help!" Max cried. He looked around for his mom...

### `prompt_ignored`

- **h07/s0**: prompt "On the first day of school, Zoe felt shy and held her mom's hand tight."
  - Note: Zoe's shyness carries over, but a shopping trip replaces the first day of school. The story ends at home without connecting the trip to school.
  - Text (146 tokens, EOS yes): Her mom said, "Let's go pick out a new dress for you." Zoe felt nervous and started to shake. When they arrived at the store, Zoe's mom showed her a pretty pink dress. Zoe smiled and said, "I like it!" Her mom said, "That's great! Let's go home and try it on." They went back home and Zoe put on the dress. She felt embarrassed but also excited. She twirled around and said, "Look at me!" Her mom smiled and said, "I knew you would feel better in that dress!" Zoe was happy and no longer felt shy....
- **h09/s0**: prompt "There was a big red truck that did not like to get dirty."
  - Note: The truck's dislike of getting dirty never enters the plot. The story follows its attempt to greet a passing car and its regret over unspecified advice.
  - Text (147 tokens, EOS yes): One day, the truck saw a small blue car on the road. The truck wanted to say hi, but the car was very fast. The truck felt sad and did not know what to do. The truck tried to reverse and go back, but it was too late. The truck got stuck on the road. The small blue car came and went past the truck. The truck felt very ashamed. It wished it had listened to the small blue car. The truck waited for the small blue car to stop. But the small blue car did not stop. It kept going and the truck could...
- **h11/s0**: prompt "The moon looked down at the sleepy town and saw one light still on."
  - Note: The story drops the moon and the one remaining light. Sarah's search for a friend never connects to either.
  - Text (215 tokens, EOS yes): It seemed so lonely and quiet. One day, a little girl named Sarah decided she wanted to find a friend. She decided to go out and explore. She wandered around the town, but she didn't find anything. She felt so lonely and sad. Suddenly, Sarah heard a voice. "Hey! What's wrong?" Sarah looked around and saw an old man sitting on a bench. He was holding a book and seemed to be looking at something in the darkness. Sarah was excited to meet someone new. She said, "Hi! I'm Sarah. What's your name?"...

## Per-position loss

![per-position loss](../experiments/error_analysis/per_position_loss.png)

Mean next-token loss by position in the story (test split, doc protocol, each story's first 512 tokens).

| Position | 0 | 15 | 63 | 127 | 255 | 511 |
|---|---|---|---|---|---|---|
| Mean loss | 1.341 | 1.023 | 0.910 | 0.911 | 0.878 | 0.791 |
| Stories | 13,537 | 13,537 | 13,537 | 12,761 | 1,487 | 244 |

## The 20 worst test stories by per-token NLL

| Rank | Doc | NLL/token | Targets | Start of story |
|---|---|---|---|---|
| 1 | 12125 | 2.517 | 133 | John and Jill had a baby. They were so excited to bring her home. They wanted her to have the best and so they starte... |
| 2 | 10278 | 2.362 | 200 | Mum and Dad had a fun suggestion for the night. They said they wanted to do something playful. So they turned off the... |
| 3 | 7372 | 2.348 | 190 | The river was so still that they could see their own reflection. Joe and his father were fishing together. "Throw the... |
| 4 | 11055 | 2.346 | 242 | Once upon a time, there was a little girl who loved to paint. Every day when she was walking in the park, she saw bea... |
| 5 | 4134 | 2.291 | 191 | On an earth far away, there was a cheerful little bug. His name was Bixby. He had a special power that no other creat... |
| 6 | 10880 | 2.263 | 143 | Once there was a butterfly called Daisy. She was very calm and loved to visit the truth. One day, she had a surprise!... |
| 7 | 8019 | 2.248 | 168 | The sun melted the ice. It was warm and the snow covering the landscape disappeared. Everything was now in full bloom... |
| 8 | 11648 | 2.246 | 128 | Once upon a time there was a human who liked to be honest. Everyday, the human tried to manage their life the best wa... |
| 9 | 9015 | 2.240 | 195 | Once upon a time, there was a lady named Lou and a puppy called Bumble. Lou was very tidy and had labelled every sing... |
| 10 | 3568 | 2.238 | 162 | Ollie liked to explore. He would grab his hat and wander off in search of something new. Today he stumbled upon a rou... |
| 11 | 10111 | 2.232 | 298 | The night was dark and still. Tom and his mom were walking together, down a path they had taken many times before. To... |
| 12 | 8577 | 2.227 | 200 | The hunter was in his cabin, feeling calm but restless. He had a plan that he wanted to attempt. He sat at his desk a... |
| 13 | 7003 | 2.226 | 174 | Mama and Papa filled the floor with blankets and cushions. They called it a nest and it was the best! Mama tucked a b... |
| 14 | 3076 | 2.216 | 134 | Tod was a gifted three year old boy. He loved to go out on the river in his kayak. Every morning he went out to the r... |
| 15 | 725 | 2.214 | 181 | Once there was a little orange crane who loved to fly. But he never seemed to lift very high into the sky. He always... |
| 16 | 10016 | 2.214 | 218 | There was a young girl called Ella. Ella had an Aunt who was very kind. Ella often went to visit her Aunt to play and... |
| 17 | 3731 | 2.201 | 239 | Once upon a time there were two cities. One of them was called Original town. In this city, everything was very uniqu... |
| 18 | 12842 | 2.197 | 176 | Once upon a time there was an elephant. She wanted to dance. The elephant moved around with grace as she practiced he... |
| 19 | 818 | 2.196 | 150 | Once upon a time there was a little girl. She was playing in the yard when she noticed some sparks coming from a fire... |
| 20 | 5540 | 2.194 | 220 | Once upon a time there was a pink princess who was very rich. She lived in a beautiful tall castle made of sparkly st... |

Observations: The 20 highest-loss test stories range from 2.19 to 2.52 nats per token, compared with 0.94 across the test set. All 20 read as stories. Some contain unusual phrasing, such as 'loved to visit the truth' (10880) and 'The pond was so dependable' (3568). Others contain grammatical errors, such as 'Joe and his father he caught' (7372). The document scores alone cannot identify which phrases drove the loss. Mean loss falls from 1.34 at token position 0 to 0.22 at position 2, then rises to 2.23 at position 8. Only 244 of 13,537 stories contribute at position 511, so the later values describe a subset of longer stories.
