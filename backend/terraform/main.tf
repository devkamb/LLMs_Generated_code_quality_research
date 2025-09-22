terraform {
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
}

provider "google" {
  project     = "coms-4020-team-12"
  region      = "us-central1"
  zone        = "us-central1-f"
  credentials = file("key.json")
}

resource "google_compute_instance" "gitlab_runner" {
  name         = "gitlab-runner-manager"
  machine_type = "n2d-standard-2"
  zone         = "us-central1-f"

  boot_disk {
    initialize_params {
      image = "projects/debian-cloud/global/images/family/debian-11"
    }
  }

  network_interface {
    network = "default"
    access_config {}
  }

  metadata_startup_script = <<-EOT
    #!/bin/bash
    apt-get update
    apt-get install -y curl git unzip
    curl -L https://packages.gitlab.com/install/repositories/runner/gitlab-runner/script.deb.sh | bash
    apt-get install -y gitlab-runner

    # Register the runner (replace REGISTRATION_TOKEN with your project token)
    gitlab-runner register \
      --non-interactive \
      --url "https://git.las.iastate.edu/" \
      --registration-token "glrt-2DD17opbyDAz5WxGGMqB" \
      --executor "shell" \
      --description "gcp-runner" \
      --tag-list "gcp" \
      --run-untagged="true" \
      --locked="false"

  EOT
}
