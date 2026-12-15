

def test_latin_leak_flags_glued_and_stray_english():
    from engine.employee_life import latin_leak
    assert latin_leak("نعرف الفلوس تتحط فين بDistinction واعي")
    assert latin_leak("الفكرة دي momentum قوي")
    assert not latin_leak("مؤشر RSI تحت 30 في EGX والسهم COMI طلع")
    assert not latin_leak("الفرق 4.89% قصاد 0.92% في 739 حالة")
