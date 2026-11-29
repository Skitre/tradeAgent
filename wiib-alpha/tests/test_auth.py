from wiib_alpha.auth import ADMIN_USER_ID, Auth, Authenticator, pick_lang


async def test_single_user_passthrough():
    auth = Authenticator("http://sim")
    assert await auth(None, "en-US") == Auth(ADMIN_USER_ID, "", "en")
    assert await auth("anything", None) == Auth(ADMIN_USER_ID, "anything", "zh")
    assert await auth("", "zh-CN") == Auth(ADMIN_USER_ID, "", "zh")


def test_pick_lang():
    assert pick_lang("en") == "en" and pick_lang("EN-GB") == "en" and pick_lang("zh-CN") == "zh" and pick_lang(None) == "zh"
