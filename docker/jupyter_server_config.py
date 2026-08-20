c = get_config()  # noqa: F821

c.ServerApp.ip = "0.0.0.0"
c.ServerApp.port = 8888
c.ServerApp.open_browser = False
c.ServerApp.root_dir = "/home/jovyan/work"

# password-based login instead of a random token
# hash for "1111", generated with:
#   python3 -c "from jupyter_server.auth import passwd; print(passwd('1111'))"
c.ServerApp.token = ""
c.ServerApp.password = "sha1:5be49d4b410e:038c90907197606c83e9a4c22869064d43d9fbee"
c.ServerApp.password_required = True

c.ServerApp.allow_remote_access = True
