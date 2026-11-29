"""Built-in voice styles: the kinds of voices people know from short-video,
vlog and commentary content, designed from scratch by VoxCPM2. Each is an
original voice made from a description — none imitates a real person, a
platform's product voice or a character.

The line each voice speaks matters as much as the description: its tone and
rhythm are copied into everything the voice later says, so every style gets
a line in its own natural register (a flat neutral sentence makes a flat voice).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Style:
    slug: str
    name_zh: str
    name_en: str
    language: str        # chinese | english
    gender: str          # f | m
    group: str           # narration | lifestyle | fun | english
    instruct: str        # VoxCPM2 voice-design description
    line: str            # what the reference clip says


STYLES: tuple[Style, ...] = (
    # ── narration / commentary ───────────────────────────────────────────
    Style("movie-commentary", "影视解说", "Film recap", "chinese", "m", "narration",
          "中年男性，影视解说风格，嗓音低沉有磁性，语速偏快，节奏紧凑，带着悬念感",
          "注意看，这个男人叫小帅。他怎么也没想到，自己只是下楼买了个早饭，就被卷进了一场惊天大案。"),
    Style("documentary", "纪录片旁白", "Documentary", "chinese", "m", "narration",
          "浑厚沉稳的中年男声，纪录片旁白，语速舒缓，饱含感情，富有感染力",
          "在遥远的青藏高原上，生活着一群顽强的生灵。它们在严寒中寻找食物，也在风雪里守护着彼此。"),
    Style("news", "新闻主播", "News anchor", "chinese", "f", "narration",
          "专业的女新闻主播，字正腔圆，声音清亮，庄重而亲切",
          "各位观众晚上好，欢迎收看今天的新闻。今天上午，全国多地迎来降温天气，气象部门提醒大家注意添衣保暖。"),
    Style("bedtime", "睡前故事", "Bedtime story", "chinese", "f", "narration",
          "温暖柔和的年轻妈妈，给孩子讲睡前故事，语速很慢，轻声细语，充满爱意",
          "从前呀，在一片大森林里，住着一只小兔子。每天晚上，它都会抬头看星星，想着星星上面，会住着谁呢？"),
    Style("grandpa", "老爷爷", "Grandpa", "chinese", "m", "narration",
          "和蔼可亲的老爷爷，声音苍老略带沙哑，语速缓慢，慈祥温暖",
          "孩子啊，爷爷年轻的时候，也跟你一样，总想着出去闯一闯。后来才明白，家才是最好的地方。"),
    Style("ceo", "霸道总裁", "Cold CEO", "chinese", "m", "narration",
          "低沉磁性的年轻男声，霸道总裁，语气冷静克制，带着压迫感，语速不快",
          "这件事，我说了算。三天之内，我要看到结果。记住，别让我失望。"),
    # ── lifestyle ────────────────────────────────────────────────────────
    Style("bestie", "温柔闺蜜", "Gentle bestie", "chinese", "f", "lifestyle",
          "二十多岁的年轻女生，声音温柔甜美，像在跟闺蜜聊天分享好物，自然亲切，带着笑意",
          "姐妹们，这个真的要吹爆！我用了一个多月，皮肤状态肉眼可见地变好了，今天就把我的私藏分享给你们。"),
    Style("genki-girl", "元气少女", "Bubbly girl", "chinese", "f", "lifestyle",
          "活泼开朗的少女，元气满满，语调上扬，充满笑意，语速稍快",
          "哈喽大家好呀！今天天气超级好，我们一起去探店吧，听说这家的甜品特别特别好吃！"),
    Style("sunny-guy", "阳光男生", "Sunny guy", "chinese", "m", "lifestyle",
          "二十岁出头的阳光男生，声音清爽干净，语气轻松自然，像在跟朋友聊天",
          "兄弟们，今天带你们体验一下这款新游戏。说实话，第一眼我就被它的画面惊艳到了，咱们直接开玩。"),
    Style("elegant", "知性御姐", "Poised woman", "chinese", "f", "lifestyle",
          "三十岁左右的成熟女性，知性从容，声音略低有质感，语速适中，自信大方",
          "职场上最重要的，不是你有多聪明，而是你能不能把复杂的事情，用最简单的话讲清楚。"),
    Style("whisper", "耳语助眠", "Whisper", "chinese", "f", "lifestyle",
          "轻声耳语的温柔女声，气声很重，声音很轻很近，像在耳边说悄悄话，非常放松",
          "嘘，放松下来。慢慢闭上眼睛，深呼吸。今天辛苦啦，好好休息吧。"),
    # ── fun / dialects ───────────────────────────────────────────────────
    Style("dongbei", "东北老铁", "Dongbei buddy", "chinese", "m", "fun",
          "东北话，幽默风趣的中年大哥，嗓门大，热情豪爽，说话带劲",
          "哎呀妈呀，老铁们，这玩意儿老带劲了！咱东北人说话就是实在，好使就是好使，绝对不忽悠你。"),
    Style("sichuan", "四川辣妹", "Sichuan sister", "chinese", "f", "fun",
          "四川话，泼辣爽快的年轻女生，语气热情，节奏明快",
          "哎呀，你们晓得不嘛，这家火锅简直巴适得板！麻辣鲜香，吃一口就停不下来，赶紧喊起朋友一起来嘛。"),
    Style("cantonese", "港味粤语", "Cantonese", "chinese", "m", "fun",
          "粤语，香港本地的中年大叔，语气轻松幽默，市井亲切",
          "各位朋友大家好，今日带大家去食一间好出名嘅茶餐厅，佢哋嘅菠萝包真系一流，唔试过就走宝啦。"),
    Style("taiwan", "台湾腔", "Taiwanese accent", "chinese", "f", "fun",
          "台湾口音的年轻女生，说话软软糯糯的，语气可爱，尾音拖长",
          "欸你知道吗，我昨天去夜市吃到超好吃的鸡排，真的是超级无敌好吃的啦，下次一定要带你去！"),
    Style("kid", "萌娃", "Little kid", "chinese", "m", "fun",
          "五六岁的小男孩，奶声奶气，天真可爱，说话有点慢",
          "妈妈妈妈，你看天上的云朵，像不像一只大白兔呀？我好想摸一摸它哦。"),
    Style("lazy", "摆烂青年", "Slacker", "chinese", "m", "fun",
          "慵懒拖沓的年轻男声，有气无力，带点丧和无奈，语速很慢，很好笑",
          "唉，又是周一，我真的不想上班。能不能让我再睡五分钟，就五分钟，求求了。"),
    Style("trickster", "机灵鬼", "Trickster", "chinese", "m", "fun",
          "调皮机灵的年轻男声，语速很快，声音尖细夸张，得意洋洋，很搞笑",
          "嘿嘿，俺来也！这点小事儿可难不倒俺，看俺一个跟头翻过去，保证给你办得妥妥的！"),
    # ── English ──────────────────────────────────────────────────────────
    Style("youtuber", "YouTube 博主", "YouTuber", "english", "m", "english",
          "An energetic young American man, YouTube tutorial host, friendly, upbeat and natural",
          "Hey guys, welcome back to the channel! Today I'm going to show you three simple tricks "
          "that will totally change the way you edit your videos."),
    Style("vlogger", "Vlog 女生", "Vlogger", "english", "f", "english",
          "A cheerful young American woman, casual vlog style, warm, chatty and natural",
          "Okay, so I just got back from the farmers market, and honestly, I found the cutest little "
          "coffee shop on the way home."),
    Style("trailer", "预告片", "Trailer voice", "english", "m", "english",
          "A deep, dramatic middle-aged man, movie trailer narrator, slow, powerful and gravelly",
          "In a world where nothing is what it seems, one man will risk everything to uncover the truth."),
    Style("british", "英式旁白", "British narrator", "english", "f", "english",
          "A calm British woman in her forties, nature documentary narrator, elegant, warm and clear",
          "Deep in the heart of the rainforest, a quiet drama unfolds, one that has played out for "
          "millions of years."),
    Style("podcaster", "播客主持", "Podcaster", "english", "m", "english",
          "A relaxed American man in his thirties, podcast host, warm, thoughtful and conversational",
          "So here's the thing nobody tells you about starting a business. The hard part isn't the idea. "
          "It's showing up, every single day."),
    Style("cartoon", "卡通角色", "Cartoon", "english", "m", "english",
          "A playful cartoon character voice, squeaky, bouncy and very funny, fast excited speech",
          "Oh boy, oh boy! Did somebody say pizza? Because I am absolutely, positively starving!"),
)


# Explainer styles (added for 1.6.3): designed to match the measured pitch,
# pace and pitch range of popular Chinese explainer videos, without cloning
# anyone. Kept here so the shipped clips' descriptions stay documented.
EXPLAINER_STYLES: tuple[Style, ...] = (
    Style("explainer", "科普讲述", "Explainer", "chinese", "m", "narration",
          "三十岁左右的男性，音色温暖、音高中等不低沉，科普视频旁白，像跟朋友讲故事一样娓娓道来，语速偏慢，自然停顿，轻松口语化，录音棚干净录音",
          "你可能没想过，每天多喝一杯奶茶，身体会发生什么变化。第一周，你几乎感觉不到任何不同。可到了第二个月，问题就开始慢慢冒出来了。"),
    Style("business-explainer", "商业解读", "Business explainer", "chinese", "f", "narration",
          "二十多岁的年轻女性，声音清亮干脆，财经商业科普视频解说，语速偏快、节奏利落，自信有条理，像在跟观众分析一个故事，不是播新闻，干净录音",
          "这家公司十年前还只是一家小酒店，如今却成了行业里最赚钱的玩家之一。它到底做对了什么？答案，可能就藏在一个不起眼的细节里。"),
)


# November 2026 round: what the user asked for after 1.17.0. Chinese only (the
# English voices were fine): short-video staples, voices with a premium feel,
# and delivery styles of creators whose videos do well. For the last group the
# pace, pauses, median pitch and pitch range of ten public videos were measured
# on vocals separated from the music (2026-11-21, ~/Library/Caches/ThunderTalk-bench/
# voices-2026-11/refs/measure.json) and written into the descriptions as words.
# Nobody is cloned or named: every clip is designed from the description alone.
# Lines follow the spoken-Chinese rules in the writing-explainer-copy skill
# (whole sentences, two-character words, a particle where a person would use one).
STYLES_2026_11: tuple[Style, ...] = (
    # ── creator delivery styles (measured) ──────────────────────────────
    Style("calm-explainer", "冷静讲解", "Calm explainer", "chinese", "m", "creator",   # 157 Hz, 4.1 字/秒, 14 st
          "三十岁左右的男性，音高中等，声音干净克制，科普短片的解说，语速平稳不快，咬字清楚，冷静理性，不渲染情绪，"
          "像在把一件复杂的事情讲明白，录音棚干净录音",
          "一件短袖的成本到底是多少呢？我们把它拆开来看。面料、人工、运输，每一项加在一起，其实比你想象的要低得多。"),
    Style("fast-finance", "快节奏财经", "Fast finance", "chinese", "f", "creator",     # 190 Hz, 6.1 字/秒, few pauses
          "二十七八岁的女性，音高中等偏低，声音干净有颗粒感，财经科普视频，语速很快但是每个字都清楚，"
          "像跟朋友聊天一样把事情讲透，带一点笑意，不端着，不是播音腔",
          "这个游戏你可能没有玩过，但是你一定听说过。它的背后是一场上千亿的豪赌，今天咱们就来聊一聊，这些钱到底是怎么花出去的。"),
    Style("deadpan-rant", "冷面吐槽", "Deadpan rant", "chinese", "m", "creator",       # 113 Hz, 6.5 字/秒, 6.6 st, no pauses
          "三十多岁的男性，嗓音偏低，语速非常快，几乎不换气，语调很平，面无表情地吐槽，冷幽默，越平静越好笑",
          "这位老师的操作，只能说非常魔幻。骂他的人可以绕地球整整一圈，但是你猜怎么着，他一点儿都不慌，甚至还想再来一次。"),
    Style("history-yarn", "历史评书", "History yarn", "chinese", "m", "creator",       # 163 Hz, 4.6 字/秒, 25 pauses/min
          "三十多岁的男性，音高中等，讲历史故事，带一点说书人的腔调和幽默感，抑扬顿挫很明显，停顿多，娓娓道来又带着一点坏笑",
          "话说这位老爷子，年轻的时候可不是什么省油的灯。那一年，他只带了三个人，就干成了一件谁都不敢想的大事。"),
    Style("culture-talk", "人文讲述", "Culture talk", "chinese", "f", "creator",       # 214 Hz, 3.7 字/秒, 23 pauses/min
          "三十岁左右的女性，声音温暖有感染力，讲诗词和人文故事，语速偏慢，停顿多，带着感叹和笑意，像在跟你分享她特别喜欢的东西",
          "你有没有发现啊，苏东坡的词，读着读着，心里就松下来了。他好像什么都经历过，可是他从来都不抱怨。"),
    Style("travel-essay", "旅行文案", "Travel essay", "chinese", "f", "creator",       # 257 Hz, slow, pauses 0.8 s
          "二十多岁的年轻女性，声音清澈干净，旅行短片的独白，语速很慢，句子之间停顿很长，克制的深情，有画面感，不煽情",
          "我也不知道，那天晚上他为什么睡不着。很多年以后，我站在同一条河边，才忽然明白，有些句子，是要等你走到那里，才看得懂的。"),
    Style("lecture-wit", "幽默讲堂", "Witty lecturer", "chinese", "m", "creator",      # 171 Hz, fast, 17.5 st
          "四十多岁的男老师，音高中等偏高，在课堂上讲案例，语速快，语调起伏很大，自带幽默，讲到好笑的地方自己也在忍着笑，很亲切",
          "张三这个人呢，他就想，哎，我凑够三个人，是不是就可以省下六块钱了？你看，人为了省这六块钱，能想出多少办法来。"),
    Style("deep-report", "深度解说", "Deep report", "chinese", "m", "creator",         # 5.4 字/秒, steady, 9 st
          "三十多岁的男性，声音低沉厚实，纪实类长视频的解说，语速偏快而且很稳，严肃克制，有分量，像在读一篇深度报道",
          "二十年的时间，和无数种诈骗手段死磕之后，这套系统终于给整个金融体系，装上了一道刹车。"),
    # ── short-video staples ─────────────────────────────────────────────
    Style("late-night", "深夜电台", "Late-night radio", "chinese", "m", "shortvideo",
          "三十多岁的男性，嗓音低沉温柔，带着气声，深夜情感电台的主播，语速很慢，贴着话筒轻声说话，很治愈",
          "这么晚了，还没有睡吧。没关系，今天过得不好也没有关系。你已经很努力了，剩下的事情，就交给明天吧。"),
    Style("healing", "治愈女声", "Healing voice", "chinese", "f", "shortvideo",
          "二十多岁的女性，声音轻柔温暖，情感类短视频的旁白，语速慢，像在安慰一个朋友，真诚不做作",
          "后来我才明白，不是所有的事情都要有一个结果。有些人，能陪你走一段路，就已经很好了。"),
    Style("motivation", "励志口播", "Motivation", "chinese", "m", "shortvideo",
          "三十岁左右的男性，声音坚定有力量，励志短视频的口播，语速中等，重音清楚，不喊也不吼，沉着地给人打气",
          "你现在觉得难，是因为你正在走上坡路。别停下来，再坚持一下，等到回头看的时候，你会感谢今天没有放弃的自己。"),
    Style("livestream", "带货主播", "Live seller", "chinese", "f", "shortvideo",
          "二十多岁的女主播，在直播间带货，语速快，热情有感染力，声音明亮，节奏感很强，真诚地推荐",
          "姐妹们看过来，这个价格我只说一遍！今天直播间拍一发三，库存真的不多了，喜欢的姐妹直接拍，不要犹豫！"),
    Style("suspense", "悬疑故事", "Suspense", "chinese", "m", "shortvideo",
          "中年男性，嗓音低而且略带沙哑，讲悬疑故事，语速慢，压着声音，句尾留白，让人后背发凉",
          "那天夜里十二点，他听见有人在敲门。可是他明明记得，这栋楼的六层，已经空了整整三年。"),
    Style("foodie", "美食探店", "Foodie", "chinese", "m", "shortvideo",
          "二十多岁的男生，探店博主，声音有活力，带着刚吃到好东西的兴奋，口语化，接地气",
          "朋友们，这家店我真的忍不住要说，一口咬下去，外面是脆的，里面还在流汁，三十块钱吃到撑，谁懂啊！"),
    Style("game-cast", "游戏解说", "Game caster", "chinese", "m", "shortvideo",
          "二十岁出头的男生，游戏解说，语速快，情绪饱满，带着激动和调侃，声音清亮",
          "注意看这一波操作！残血反杀，一打三！兄弟们，这就是为什么我说，这个英雄现在就是版本答案。"),
    Style("audiobook", "有声书", "Audiobook", "chinese", "f", "shortvideo",
          "三十岁左右的女性，有声书演播，声音细腻干净，叙事感强，语速平稳，人物的情绪点到为止",
          "她推开门的时候，雨刚好停了。院子里的桂花落了一地，空气里全是甜的。她忽然想起来，上一次回来，已经是七年前的事情了。"),
    Style("tech-review", "数码评测", "Tech review", "chinese", "m", "shortvideo",
          "二十七八岁的男性，数码评测博主，声音清爽自信，语速中等偏快，逻辑清楚，干净利落，带一点轻松的调侃",
          "先说结论，这台机器我用了两周，优点很明显，缺点也很真实。屏幕和续航，是我觉得它最值得买的两个理由。"),
    # ── premium ─────────────────────────────────────────────────────────
    Style("brand-film-m", "品牌片男声", "Brand film (male)", "chinese", "m", "premium",
          "四十岁左右的男性，声音低沉醇厚有质感，高端品牌宣传片的旁白，语速很慢，字字有分量，留白多，沉稳大气，有电影感",
          "有些东西，时间拿不走。一针，一线，一道弧度。三十年，我们只做一件事情，把它做到最好。"),
    Style("brand-film-f", "品牌片女声", "Brand film (female)", "chinese", "f", "premium",
          "三十多岁的女性，声音优雅从容，略低有磁性，高端品牌广告的旁白，语速慢，克制而有力量，高级感",
          "真正的好，从来不急着被看见。它在细节里，在分寸里，在你每一次不经意的触碰里。"),
    Style("documentary-f", "纪录片女声", "Documentary (female)", "chinese", "f", "premium",
          "四十岁左右的女性，声音温润沉静，人文纪录片的旁白，语速舒缓，娓娓道来，有温度也有阅历",
          "清晨五点，这座小城还没有醒来。巷子口的早点铺，已经亮起了灯。四十年了，老板娘每天都是第一个到的。"),
    Style("podcast-f", "播客女声", "Podcast (female)", "chinese", "f", "premium",
          "三十岁左右的女性，播客主播，声音松弛自然，带一点沙哑的质感，像坐在你对面聊天，语速自然，有思考的停顿，偶尔带着笑",
          "我最近一直在想一个问题啊，就是我们为什么那么害怕无聊。其实你想想，小时候的我们，才是最会跟无聊相处的。"),
    Style("podcast-m", "播客男声", "Podcast (male)", "chinese", "m", "premium",
          "三十多岁的男性，播客主播，声音松弛有磁性，像朋友之间聊天，语速自然，有停顿，真实，不是播音腔",
          "其实吧，我以前也觉得这件事情挺简单的。后来真的自己做了一遍才发现，哎，完全不是那么回事。"),
)

# Fun round (2026-11-28): short-video "搞怪" voices people reach for in 剪映/抖音-style edits.
# All original: each is a description, none imitates a real person, character or a platform's voice.
STYLES_2026_11_FUN: tuple[Style, ...] = (
    Style("variety-hype", "综艺花字", "Variety-show hype", "chinese", "m", "fun",
          "综艺节目的夸张男声旁白，情绪饱满，抑扬顿挫很大，语速忽快忽慢，带点调侃，像在给花字配音",
          "注意！前方高能！只见他自信满满地走上台，下一秒——当场翻车！全场观众：我们不认识他。"),
    Style("hutong-grandpa", "胡同大爷", "Hutong grandpa", "chinese", "m", "fun",
          "北京胡同里的老大爷，慢悠悠的京腔，儿化音多，语气悠闲，爱唠嗑，带点幽默",
          "嘿，小伙子，你这事儿啊，甭着急。来，先喝口茶，咱慢慢儿聊，天塌不下来。"),
    Style("dongbei-big-bro", "东北大哥", "Dongbei big bro", "chinese", "m", "fun",
          "东北口音的大哥，嗓门洪亮，豪爽热情，说话自带喜感，节奏紧凑",
          "哎我跟你说，这事儿包在我身上！你就瞅好吧，保准给你整得明明白白、板板正正的！"),
    Style("hk-mandarin", "港普", "HK-accented Mandarin", "chinese", "m", "fun",
          "带浓重粤语口音的普通话，香港中年男人，语气轻松，有点憨，夹杂几个粤语词",
          "各位朋友，今日呢我同大家介绍一下，这个东西真的好好用的，你一试就知道，冇得顶啊。"),
    Style("deadpan-anchor", "反差播音腔", "Deadpan anchor", "chinese", "f", "fun",
          "非常正经的女播音员腔，字正腔圆，一本正经，但在念很好笑的内容，严肃中带反差",
          "据本台记者报道，今天上午，一只橘猫成功偷吃了主人的整条鱼，目前当事猫情绪稳定，拒不认错。"),
    Style("sassy-auntie", "吐槽阿姨", "Sassy auntie", "chinese", "f", "fun",
          "热心又爱吐槽的中年阿姨，语速快，语气夸张，爱用反问，市井味十足",
          "哎哟喂，你瞧瞧你这屋子乱的，袜子都能自己走路了！不是我说你，年轻人能不能勤快点儿？"),
    Style("drama-queen", "戏精", "Drama queen", "chinese", "f", "fun",
          "年轻女生，情绪极其夸张，像在演苦情剧，一会儿哭腔一会儿惊叫，非常戏剧化",
          "什么？！你居然把我最后一块蛋糕吃了？！你知不知道，那是我留给明天的自己的……"),
    Style("tiny-monster", "小怪兽", "Tiny monster", "chinese", "m", "fun",
          "卡通小怪兽的声音，声音尖细，有点沙哑，说话蹦蹦跳跳，调皮又可爱",
          "嘿嘿嘿，我是住在你床底下的小怪兽！别怕别怕，我只是想借一包薯片吃吃嘛。"),
    Style("robot-announcer", "机器人播报", "Robot announcer", "chinese", "m", "fun",
          "冷静平稳的机器人播报员，语调平直，每个字都很清楚，节奏均匀，没有感情",
          "系统提示：您的快乐值已低于百分之二十，请立即补充奶茶一杯。本次提醒，到此结束。"),
    Style("horror-whisper", "恐怖故事", "Horror whisper", "chinese", "m", "fun",
          "低沉的男声，压着嗓子讲恐怖故事，语速很慢，停顿很长，阴森神秘",
          "那天晚上，楼道里的灯，一盏一盏地灭了。我听见身后，有人，轻轻地，叫了我的名字。"),
    Style("hype-coach", "热血教练", "Hype coach", "english", "m", "fun",
          "An over-the-top American sports coach, shouting with huge energy, fast, punchy and funny",
          "Let's go, let's go! You call that a push-up? I've seen spaghetti with more backbone! One more!"),
    Style("posh-butler", "英式管家", "Posh butler", "english", "m", "fun",
          "A very proper, dry British butler, slow, polite and quietly sarcastic",
          "Your toast, sir, has been burned to perfection. I took the liberty of informing the fire brigade."),
)


# Social-media signature voices (2026-11-29): the archetypes people know from CapCut/剪映/抖音 and
# TikTok's built-in readers. Designed from descriptions (sound-alike in role, pace and energy),
# never cloned from a platform's or a person's recordings, and named generically.
STYLES_2026_11_SOCIAL: tuple[Style, ...] = (
    Style("viral-recap", "爆款解说", "Viral recap", "chinese", "m", "social",
          "年轻男声，音色明亮略带鼻音，语速很快，咬字利落，情绪始终在线，像抖音上最火的电影解说，句尾干脆不拖音",
          "注意看，这个男人叫小帅。他刚下班回家，就发现自己的冰箱里，多了一个不属于他的东西。"),
    Style("monkey-king", "猴王腔", "Monkey king", "chinese", "m", "social",
          "调皮的猴王嗓音，声音尖亮，略带沙哑，语调上扬，说话蹦蹦跳跳，带着得意和挑衅，经典神话剧配音的感觉",
          "嘿嘿，俺老孙来也！就你这点小把戏，还想瞒过俺的火眼金睛？看棒！"),
    Style("piggy-monk", "憨憨猪哥", "Piggy monk", "chinese", "m", "social",
          "憨厚贪吃的胖和尚嗓音，声音粗而闷，带点鼻音，慢吞吞，爱抱怨又好笑",
          "哎呀猴哥，咱歇会儿吧，俺老猪肚子都饿扁了，前面那户人家，好像在蒸馒头呢。"),
    Style("roaring-bro", "咆哮哥", "Roaring bro", "chinese", "m", "social",
          "情绪崩溃的咆哮男声，音量很大，一句比一句激动，连珠炮一样不停顿，夸张又搞笑",
          "有没有！有没有！我就问你有没有！说好的五分钟，你看看现在几点了！几点了！"),
    Style("emperor", "皇上", "The emperor", "chinese", "m", "social",
          "古装剧里的皇帝，声音浑厚威严，语速缓慢，拖长音，居高临下，带点慵懒",
          "朕……知道了。此事，就交给爱卿去办吧。办好了，朕重重有赏；办砸了嘛……退下吧。"),
    Style("strict-nanny", "恶嬷嬷", "Strict nanny", "chinese", "f", "social",
          "宫斗剧里尖酸刻薄的老嬷嬷，嗓音尖细沙哑，阴阳怪气，语气凶狠",
          "哼，小蹄子，规矩都学到哪里去了？今儿个不把这院子扫干净，就别想吃饭！"),
    Style("blunt-sister", "直爽大姐", "Blunt sister", "chinese", "f", "social",
          "说话直来直去的东北大姐，嗓门敞亮，语速快，干脆利落，有点泼辣，很有喜感",
          "我跟你说啊，这事儿就这么定了，你也别磨叽了，行就行，不行拉倒，多大点事儿！"),
    Style("story-mambo", "讲故事姐姐", "Story sister", "chinese", "f", "social",
          "温柔又俏皮的年轻女声，讲故事时声音软软的，起伏明显，带着笑意，像在哄人听睡前故事",
          "从前有一只小兔子，它特别特别爱吃胡萝卜。有一天呀，它在森林里发现了一根，比它还高的胡萝卜！"),
    Style("taiwan-guy", "台湾男生", "Taiwanese guy", "chinese", "m", "social",
          "台湾年轻男生，台湾腔明显，说话温和，尾音上扬，常带语气词，像在跟朋友聊天",
          "欸我跟你讲喔，这家店真的超好吃的啦，你一定要来试试看，不好吃我请客好不好。"),
    Style("epic-narrator", "壮阔旁白", "Epic narrator", "chinese", "m", "social",
          "浑厚宏大的史诗男声旁白，低沉有磁性，语速沉稳，气势磅礴，像大片和纪录片开场",
          "五千年前，在这片辽阔的土地上，一个古老的文明，正悄然崛起。"),
    Style("asmr-f", "ASMR 女声", "ASMR (female)", "chinese", "f", "social",
          "贴着麦克风的轻柔女声耳语，气声很多，非常慢，很安静，让人放松想睡",
          "放轻松……慢慢地，深呼吸……今天辛苦了，现在什么都不用想，闭上眼睛就好。"),
    Style("asmr-m", "ASMR 男声", "ASMR (male)", "chinese", "m", "social",
          "低沉温柔的男声耳语，贴近麦克风，气声明显，语速很慢，温暖安心",
          "嘘……别说话，听我说。今晚的月亮很亮，你很安全，慢慢睡吧，我在这里。"),
    Style("clickbait", "八卦营销号", "Clickbait gossip", "chinese", "m", "social",
          "营销号男声，语气夸张又神秘，故意制造悬念，抑扬顿挫很大，带点幸灾乐祸",
          "震惊！某知名网红深夜现身街头，身边的神秘人竟然是他！真相让所有人都没想到！"),
    Style("gossip-girl", "娱乐扒妹", "Gossip girl", "chinese", "f", "social",
          "爱八卦的年轻女生，语速快，语气兴奋又神秘，像在跟闺蜜爆料，时不时压低声音",
          "姐妹们，我跟你们说个大瓜！就是那个，对，就是他，昨天被拍到了，你们猜跟谁在一起？"),
    Style("web-novel", "网文解说", "Web-novel recap", "chinese", "m", "social",
          "网络小说推文男声，节奏紧凑，语气爽快，充满反转的兴奋感，像在讲逆袭爽文",
          "他本是被退婚的废柴少爷，谁也没想到，三年之后，他带着一身神秘力量，强势归来！"),
    Style("lazy-lamb", "慵懒小羊", "Lazy lamb", "chinese", "m", "social",
          "卡通小羊的声音，奶声奶气，懒洋洋的，拖着长音，像刚睡醒，很可爱",
          "哎呀……好困呀……能不能再睡五分钟……就五分钟嘛……"),
    Style("dopey-bear", "憨憨熊", "Dopey bear", "chinese", "m", "social",
          "憨厚的卡通熊嗓音，声音低沉圆润，带东北口音，反应慢半拍，傻乎乎的很可爱",
          "俺也不知道咋回事儿，蜂蜜罐子它自己就空了，真不是俺吃的，俺发誓！"),
    Style("drama-princess", "琼瑶女主", "Drama princess", "chinese", "f", "social",
          "古装言情剧女主角，声音柔弱婉转，带着哭腔，情绪浓烈，一字一顿，深情又委屈",
          "你知不知道，我等了你多少个日日夜夜……你怎么可以，就这样，丢下我一个人……"),
    Style("buddha", "佛祖", "The Buddha", "chinese", "m", "social",
          "庄严慈悲的佛祖嗓音，极其低沉浑厚，语速很慢，带着回响般的空灵感，平静而有威严",
          "阿弥陀佛。施主，放下执念，方得自在。一切因缘，自有定数。"),
    Style("tiktok-reader", "TikTok 朗读女声", "TikTok reader", "english", "f", "social",
          "A bright, upbeat young American woman reading on-screen text, slightly synthetic and very even, cheerful, clear and a little fast",
          "Wait for it. This is my cat, and she has absolutely no idea what is about to happen."),
    Style("granny-en", "外婆", "Granny", "english", "f", "social",
          "A sweet, slightly shaky elderly grandmother, warm and slow, gently amused",
          "Oh sweetie, back in my day we didn't have phones. We had to yell across the street, and we liked it."),
    Style("wacky-en", "搞怪男声", "Wacky", "english", "m", "social",
          "A goofy cartoon-like man with a high, squeaky, elastic voice, fast and full of silly energy",
          "Hey hey hey! Guess who just ate the last slice of pizza? That's right, this guy! Woo-hoo!"),
)

# VOICE_SET=2026-11 makes the candidate tools (design / score / lab page) work on that round alone.
import os as _os  # noqa: E402

if _os.environ.get("VOICE_SET") == "2026-11":
    STYLES = STYLES_2026_11
elif _os.environ.get("VOICE_SET") == "2026-11-fun":
    STYLES = STYLES_2026_11_FUN
elif _os.environ.get("VOICE_SET") == "2026-11-social":
    STYLES = STYLES_2026_11_SOCIAL
