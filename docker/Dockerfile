FROM jupyter/scipy-notebook:latest

USER root

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY jupyter_server_config.py /home/${NB_USER}/.jupyter/jupyter_server_config.py
RUN chown ${NB_UID}:${NB_GID} /home/${NB_USER}/.jupyter/jupyter_server_config.py

USER ${NB_UID}
WORKDIR /home/${NB_USER}/work
