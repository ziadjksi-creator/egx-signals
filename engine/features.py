"""The Scout's toolkit: every indicator, candlestick, indicator event and chart pattern for one stock."""
from . import indicators as ind, candles, signals, chart

# name -> (Arabic name, group, direction: +1 bullish / -1 bearish / 0 neutral)
NAMES = {
    # candlesticks
    "hammer": ("المطرقة", "شموع", 1), "inverted_hammer": ("المطرقة المقلوبة", "شموع", 1),
    "dragonfly_doji": ("دوجي اليعسوب", "شموع", 1), "bullish_engulfing": ("الابتلاع الشرائي", "شموع", 1),
    "piercing_line": ("الخط الثاقب", "شموع", 1), "morning_star": ("نجمة الصباح", "شموع", 1),
    "three_white_soldiers": ("الجنود الثلاثة البيض", "شموع", 1), "bullish_harami": ("هارامي شرائي", "شموع", 1),
    "tweezer_bottom": ("قاع الملقاط", "شموع", 1), "bullish_marubozu": ("ماروبوزو صاعد", "شموع", 1),
    "doji": ("دوجي", "شموع", 0),
    "shooting_star": ("الشهاب", "شموع", -1), "hanging_man": ("الرجل المشنوق", "شموع", -1),
    "gravestone_doji": ("دوجي شاهد القبر", "شموع", -1), "bearish_engulfing": ("الابتلاع البيعي", "شموع", -1),
    "dark_cloud_cover": ("الغطاء السحابي الداكن", "شموع", -1), "evening_star": ("نجمة المساء", "شموع", -1),
    "three_black_crows": ("الغربان الثلاثة السود", "شموع", -1), "bearish_harami": ("هارامي بيعي", "شموع", -1),
    "tweezer_top": ("قمة الملقاط", "شموع", -1), "bearish_marubozu": ("ماروبوزو هابط", "شموع", -1),
    # indicator events
    "golden_cross": ("التقاطع الذهبي 50/200", "مؤشرات", 1), "ma_cross_20_50": ("متوسط 20 يعبر فوق 50", "مؤشرات", 1),
    "macd_cross": ("تقاطع الماكد", "مؤشرات", 1), "macd_cross_below0": ("تقاطع الماكد تحت الصفر", "مؤشرات", 1),
    "macd_zero_cross": ("الماكد يعبر الصفر", "مؤشرات", 1),
    "rsi_oversold_bounce": ("RSI يخرج من التشبع البيعي", "مؤشرات", 1), "rsi_50_cross": ("RSI يعبر 50", "مؤشرات", 1),
    "stoch_oversold_cross": ("تقاطع الاستوكاستك من التشبع", "مؤشرات", 1),
    "bb_lower_bounce": ("ارتداد من بولينجر السفلي", "مؤشرات", 1),
    "bb_squeeze_breakout": ("اختراق بعد انضغاط بولينجر", "مؤشرات", 1),
    "kumo_breakout": ("اختراق سحابة الإيشيموكو", "مؤشرات", 1),
    "tk_cross": ("تقاطع تنكن وكيجن فوق السحابة", "مؤشرات", 1),
    "adx_trend_start": ("بداية ترند قوي ADX", "مؤشرات", 1), "dmi_cross": ("تقاطع DMI", "مؤشرات", 1),
    "high_52w_breakout": ("اختراق قمة 52 أسبوع", "مؤشرات", 1), "donchian_breakout": ("اختراق قمة 20 يوم", "مؤشرات", 1),
    "volume_breakout": ("اختراق بحجم تداول عالي", "مؤشرات", 1),
    "pullback_sma50": ("ارتداد من متوسط 50 في ترند صاعد", "مؤشرات", 1),
    "pullback_ema20": ("ارتداد من متوسط 20 في ترند صاعد", "مؤشرات", 1),
    "obv_accumulation": ("تجميع على OBV", "مؤشرات", 1), "mfi_oversold_bounce": ("MFI يخرج من التشبع", "مؤشرات", 1),
    "trend_scan_up": ("ترند صاعد قوي إحصائيًا (Trend scanning)", "مؤشرات", 1),
    "cusum_up": ("تحول صاعد حقيقي في السعر (CUSUM)", "مؤشرات", 1),
    "nr7_breakout": ("اختراق بعد أضيق مدى في 7 أيام (NR7)", "مؤشرات", 1),
    "vcp_breakout": ("اختراق بعد انكماش التذبذب (VCP)", "مؤشرات", 1),
    "gap_and_go": ("فجوة صاعدة بحجم عالي وكمّل (Gap & Go)", "مؤشرات", 1),
    "inside_breakout": ("اختراق بعد شمعة داخلية", "مؤشرات", 1),
    "connors_rsi2": ("ارتداد RSI(2) في ترند صاعد (كونورز)", "استراتيجيات", 1),
    "williams_r_bounce": ("ويليامز %R يخرج من التشبع", "مؤشرات", 1),
    "keltner_breakout": ("اختراق قناة كيلتنر", "مؤشرات", 1),
    "supertrend_flip": ("السوبرترند قلب صاعد", "مؤشرات", 1),
    "psar_flip": ("البارابوليك سار قلب صاعد", "مؤشرات", 1),
    "cci_bounce": ("CCI يخرج من -100", "مؤشرات", 1),
    "aroon_cross": ("تقاطع أرون صاعد", "مؤشرات", 1),
    "turtle_55": ("اختراق قمة 55 يوم (السلاحف)", "استراتيجيات", 1),
    "cmf_turn": ("تدفق أموال تشايكن إيجابي", "مؤشرات", 1),
    "pullback_3d": ("تصحيح 3 أيام في ترند صاعد", "استراتيجيات", 1),
    "heikin_reversal": ("انعكاس هايكن آشي", "شموع", 1),
    "roc_thrust": ("دفعة زخم 10% بحجم عالي", "استراتيجيات", 1),
    "darvas_breakout": ("اختراق صندوق داركاس", "استراتيجيات", 1),
    "base_50_high": ("قمة 50 يوم بعد قاعدة ضيقة", "استراتيجيات", 1),
    "bb_reversal_uptrend": ("ارتداد بولينجر السفلي في ترند صاعد", "استراتيجيات", 1),
    "macd_hist_turn": ("هيستوجرام الماكد قلب لفوق في ترند صاعد", "مؤشرات", 1),
    "chikou_confirm": ("تأكيد خط التشيكو فوق السحابة", "مؤشرات", 1),
    "obv_breakout": ("اختراق OBV لقمة 60 يوم", "مؤشرات", 1),
    "adx_pullback": ("ارتداد لمتوسط 20 في ترند ADX قوي", "استراتيجيات", 1),
    "breakout_retest": ("إعادة اختبار مستوى الاختراق ونجاحه", "استراتيجيات", 1),
    "vwap_reclaim": ("السعر رجع فوق VWAP 20 يوم", "مؤشرات", 1),
    "poc_bounce": ("ارتداد من أكتر سعر اتداول عنده (Volume Profile)", "استراتيجيات", 1),
    "false_breakout": ("اختراق كاذب (رجع تحت المستوى)", "استراتيجيات", -1),
    "rsi_bear_divergence": ("دايفرجنس سلبي على RSI", "مؤشرات", -1),
    # chart patterns
    "double_bottom": ("القاع المزدوج", "نماذج", 1), "triple_bottom": ("القاع الثلاثي", "نماذج", 1),
    "inv_head_shoulders": ("الرأس والكتفين المقلوب", "نماذج", 1), "asc_triangle": ("المثلث الصاعد", "نماذج", 1),
    "sym_triangle": ("المثلث المتماثل", "نماذج", 1), "falling_wedge": ("الوتد الهابط", "نماذج", 1),
    "desc_channel_breakout": ("اختراق القناة الهابطة", "نماذج", 1),
    "rectangle_breakout": ("اختراق المستطيل", "نماذج", 1), "cup_handle": ("الكوب والعروة", "نماذج", 1),
    "resistance_breakout": ("اختراق مقاومة رئيسية", "نماذج", 1), "bull_flag": ("العلم الصاعد", "نماذج", 1),
    "asc_channel_bounce": ("ارتداد من قاع القناة الصاعدة", "نماذج", 1),
    "fib_bounce": ("ارتداد فيبوناتشي 50-61.8%", "نماذج", 1), "support_bounce": ("ارتداد من دعم رئيسي", "نماذج", 1),
    "rsi_bull_divergence": ("دايفرجنس إيجابي على RSI", "نماذج", 1),
    "double_top": ("القمة المزدوجة", "نماذج", -1), "head_shoulders": ("الرأس والكتفين", "نماذج", -1),
    "desc_triangle": ("المثلث الهابط", "نماذج", -1), "rising_wedge": ("الوتد الصاعد", "نماذج", -1),
    "asc_channel_breakdown": ("كسر القناة الصاعدة", "نماذج", -1), "support_breakdown": ("كسر دعم رئيسي", "نماذج", -1),
}
BULLISH = [k for k, v in NAMES.items() if v[2] > 0]
BEARISH = [k for k, v in NAMES.items() if v[2] < 0]


def compute(df):
    """Returns (indicator frame, flags {name: bool array}, pending setups at the last bar, last-bar pattern levels)."""
    d = ind.add_all(df)
    flags = {}
    flags.update(candles.candle_flags(df))
    flags.update(signals.indicator_flags(d))
    cf, pending, last_hits = chart.chart_flags(df, d)
    flags.update(cf)
    missing = set(NAMES) - set(flags)
    assert not missing, missing
    return d, flags, pending, last_hits
