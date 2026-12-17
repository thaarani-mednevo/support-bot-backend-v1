from django.urls import path

from . import auth, views  #remove auth this is for dummy login 

urlpatterns = [
    path("api/config/", views.config),
    path("api/chat/", views.chat),
    path("api/transcribe/", views.transcribe),
    path("api/me/", auth.me),
    # TODO(REAL-AUTH): DUMMY. Remove these two when the real login is connected.
    path("api/dummy-login/", auth.dummy_login),
    path("api/dummy-logout/", auth.dummy_logout),
]