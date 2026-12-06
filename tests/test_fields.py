from extract.fields import description, money_in, total


def test_money_with_ocr_confusions():
    assert money_in("VALOR: R$ 1.234,56") == 1234.56
    assert money_in("VALOR: R$ 5l3,42") == 513.42          # l read instead of 1
    assert money_in("R$ 4.45I,57") == 4451.57               # I read instead of 1
    assert money_in("sem valor") is None


def test_total_uses_the_label_not_the_largest_number():
    text = "CHAVE DE ACESSO\n7153 8536 9914\nVALOR TOTAL DA NOTA\nR$ 4.451,57\nAUT 999.999,99"
    assert total(text, "nota_fiscal") == 4451.57
    assert total("COMPROVANTE DE VENDA\nVALOR: R$ 635,26\nAUT: 123456", "comprovante") == 635.26


def test_description_with_and_without_the_table_header():
    with_header = "DESCRIÇÃO DO PRODUTO QTD VL. UNIT\nFITA ISOLANTE 20M 7 782,42 5.476,94"
    without = "DANFE\nTECLADO USB ABNT2 5 546,32 2.731,60\nVALOR TOTAL DA NOTA\nR$ 4.451,57"
    assert description(with_header, "nota_fiscal") == "FITA ISOLANTE 20M"
    assert description(without, "nota_fiscal") == "TECLADO USB ABNT2"
    assert description("COMPROVANTE DE VENDA\nVIA CLIENTE\nMERCADINHO VILA NOVA LTDA\nCNPJ", "comprovante") \
        == "MERCADINHO VILA NOVA LTDA"
