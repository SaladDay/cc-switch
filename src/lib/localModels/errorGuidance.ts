import type { TFunction } from "i18next";

export interface ClassifiedLocalModelError {
  title: string;
  hint: string;
  rawDetail: string;
}

export function classifyLocalModelError(
  raw: string,
  t: TFunction,
): ClassifiedLocalModelError {
  const trimmed = raw.trim();
  const lower = trimmed.toLowerCase();

  if (
    lower.includes("0xc0000135") ||
    lower.includes("redistributable") ||
    lower.includes("vulkan runtime") ||
    lower.includes("vulkan-1.dll")
  ) {
    return {
      title: t("localModels.errorGuide.windowsDllTitle"),
      hint: t("localModels.errorGuide.windowsDllHint"),
      rawDetail: trimmed,
    };
  }

  if (
    lower.includes("insufficient local disk space") ||
    lower.includes("insufficient disk space") ||
    lower.includes("no space left on device") ||
    lower.includes("enospc")
  ) {
    return {
      title: t("localModels.errorGuide.diskFullTitle"),
      hint: t("localModels.errorGuide.diskFullHint"),
      rawDetail: trimmed,
    };
  }

  if (
    lower.includes("ssh authentication failed") ||
    lower.includes("permission denied (publickey") ||
    lower.includes("host key verification failed") ||
    lower.includes("remote host identification has changed") ||
    lower.includes("could not resolve ssh host") ||
    lower.includes("openssh client ('ssh') was not found") ||
    lower.includes("ssh connection to") ||
    lower.includes("ssh probe timed out")
  ) {
    return {
      title: t("localModels.errorGuide.sshTitle"),
      hint: t("localModels.errorGuide.sshHint"),
      rawDetail: trimmed,
    };
  }

  if (
    lower.includes("nvidia-ctk") ||
    lower.includes("docker group") ||
    lower.includes("docker is not installed") ||
    lower.includes("docker daemon") ||
    lower.includes("failed to pull docker image") ||
    lower.includes("nvidia container toolkit")
  ) {
    return {
      title: t("localModels.errorGuide.dockerTitle"),
      hint: t("localModels.errorGuide.dockerHint"),
      rawDetail: trimmed,
    };
  }

  if (
    lower.includes("no free gpus available") ||
    lower.includes("out of memory") ||
    lower.includes("cuda error: out of memory") ||
    lower.includes("kv cache")
  ) {
    return {
      title: t("localModels.errorGuide.vramTitle"),
      hint: t("localModels.errorGuide.vramHint"),
      rawDetail: trimmed,
    };
  }

  if (
    lower.includes("ollama was not found") ||
    lower.includes("ollama service is not reachable") ||
    lower.includes("mlx_lm") ||
    lower.includes("was not found on this machine")
  ) {
    return {
      title: t("localModels.errorGuide.engineMissingTitle"),
      hint: t("localModels.errorGuide.engineMissingHint"),
      rawDetail: trimmed,
    };
  }

  if (
    lower.includes("huggingface") ||
    lower.includes("failed downloading") ||
    lower.includes("download stream interrupted") ||
    lower.includes("timed out") ||
    lower.includes("connection reset") ||
    lower.includes("tls") ||
    lower.includes("dns") ||
    lower.includes("status 401") ||
    lower.includes("status 403") ||
    lower.includes("status 404") ||
    lower.includes("http 5") ||
    lower.includes("reqwest")
  ) {
    return {
      title: t("localModels.errorGuide.networkTitle"),
      hint: t("localModels.errorGuide.networkHint"),
      rawDetail: trimmed,
    };
  }

  if (
    lower.includes("deploy cancelled") ||
    lower.includes("cancelled by user")
  ) {
    return {
      title: t("localModels.deploy.stageCancelled"),
      hint: t("localModels.errorGuide.cancelledHint"),
      rawDetail: trimmed,
    };
  }

  return {
    title: t("localModels.deploy.stageFailed"),
    hint: t("localModels.errorGuide.genericHint"),
    rawDetail: trimmed,
  };
}
