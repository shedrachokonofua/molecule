//! Satisfies every `wasi:sockets` import of a component with access-denied stubs.
//!
//! The only resource handed out is `network`, which grants no connectivity on its own.
//! Every constructor of a socket, stream or resolver returns access-denied, so no guest
//! can hold one, and their `subscribe` methods are unreachable.

wit_bindgen::generate!({
    path: "wit",
    world: "deny-sockets",
    generate_all,
});

use exports::wasi::sockets::{
    instance_network, ip_name_lookup, network, tcp, tcp_create_socket, udp, udp_create_socket,
};
use network::ErrorCode;
use wasi::io::poll::Pollable;
use wasi::io::streams::{InputStream, OutputStream};

struct Component;
export!(Component);

struct Network;
struct TcpSocket;
struct UdpSocket;
struct IncomingDatagramStream;
struct OutgoingDatagramStream;
struct ResolveAddressStream;

fn denied<T>() -> Result<T, ErrorCode> {
    Err(ErrorCode::AccessDenied)
}

fn unreachable_subscribe(resource: &str) -> Pollable {
    unreachable!("{resource} is never constructed, so subscribe cannot be called")
}

impl network::GuestNetwork for Network {}

impl network::Guest for Component {
    type Network = Network;
}

impl instance_network::Guest for Component {
    fn instance_network() -> network::Network {
        network::Network::new(Network)
    }
}

impl ip_name_lookup::GuestResolveAddressStream for ResolveAddressStream {
    fn resolve_next_address(&self) -> Result<Option<network::IpAddress>, ErrorCode> {
        denied()
    }

    fn subscribe(&self) -> Pollable {
        unreachable_subscribe("resolve-address-stream")
    }
}

impl ip_name_lookup::Guest for Component {
    type ResolveAddressStream = ResolveAddressStream;

    fn resolve_addresses(
        _network: network::NetworkBorrow<'_>,
        _name: String,
    ) -> Result<ip_name_lookup::ResolveAddressStream, ErrorCode> {
        denied()
    }
}

impl tcp::GuestTcpSocket for TcpSocket {
    fn start_bind(
        &self,
        _network: network::NetworkBorrow<'_>,
        _local_address: network::IpSocketAddress,
    ) -> Result<(), ErrorCode> {
        denied()
    }

    fn finish_bind(&self) -> Result<(), ErrorCode> {
        denied()
    }

    fn start_connect(
        &self,
        _network: network::NetworkBorrow<'_>,
        _remote_address: network::IpSocketAddress,
    ) -> Result<(), ErrorCode> {
        denied()
    }

    fn finish_connect(&self) -> Result<(InputStream, OutputStream), ErrorCode> {
        denied()
    }

    fn start_listen(&self) -> Result<(), ErrorCode> {
        denied()
    }

    fn finish_listen(&self) -> Result<(), ErrorCode> {
        denied()
    }

    fn accept(&self) -> Result<(tcp::TcpSocket, InputStream, OutputStream), ErrorCode> {
        denied()
    }

    fn local_address(&self) -> Result<network::IpSocketAddress, ErrorCode> {
        denied()
    }

    fn remote_address(&self) -> Result<network::IpSocketAddress, ErrorCode> {
        denied()
    }

    fn is_listening(&self) -> bool {
        false
    }

    fn set_listen_backlog_size(&self, _value: u64) -> Result<(), ErrorCode> {
        denied()
    }

    fn keep_alive_enabled(&self) -> Result<bool, ErrorCode> {
        denied()
    }

    fn set_keep_alive_enabled(&self, _value: bool) -> Result<(), ErrorCode> {
        denied()
    }

    fn keep_alive_idle_time(&self) -> Result<tcp::Duration, ErrorCode> {
        denied()
    }

    fn set_keep_alive_idle_time(&self, _value: tcp::Duration) -> Result<(), ErrorCode> {
        denied()
    }

    fn keep_alive_interval(&self) -> Result<tcp::Duration, ErrorCode> {
        denied()
    }

    fn set_keep_alive_interval(&self, _value: tcp::Duration) -> Result<(), ErrorCode> {
        denied()
    }

    fn keep_alive_count(&self) -> Result<u32, ErrorCode> {
        denied()
    }

    fn set_keep_alive_count(&self, _value: u32) -> Result<(), ErrorCode> {
        denied()
    }

    fn hop_limit(&self) -> Result<u8, ErrorCode> {
        denied()
    }

    fn set_hop_limit(&self, _value: u8) -> Result<(), ErrorCode> {
        denied()
    }

    fn receive_buffer_size(&self) -> Result<u64, ErrorCode> {
        denied()
    }

    fn set_receive_buffer_size(&self, _value: u64) -> Result<(), ErrorCode> {
        denied()
    }

    fn send_buffer_size(&self) -> Result<u64, ErrorCode> {
        denied()
    }

    fn set_send_buffer_size(&self, _value: u64) -> Result<(), ErrorCode> {
        denied()
    }

    fn subscribe(&self) -> Pollable {
        unreachable_subscribe("tcp-socket")
    }

    fn shutdown(&self, _shutdown_type: tcp::ShutdownType) -> Result<(), ErrorCode> {
        denied()
    }
}

impl tcp::Guest for Component {
    type TcpSocket = TcpSocket;
}

impl tcp_create_socket::Guest for Component {
    fn create_tcp_socket(
        _address_family: network::IpAddressFamily,
    ) -> Result<tcp::TcpSocket, ErrorCode> {
        denied()
    }
}

impl udp::GuestUdpSocket for UdpSocket {
    fn start_bind(
        &self,
        _network: network::NetworkBorrow<'_>,
        _local_address: network::IpSocketAddress,
    ) -> Result<(), ErrorCode> {
        denied()
    }

    fn finish_bind(&self) -> Result<(), ErrorCode> {
        denied()
    }

    fn stream(
        &self,
        _remote_address: Option<network::IpSocketAddress>,
    ) -> Result<(udp::IncomingDatagramStream, udp::OutgoingDatagramStream), ErrorCode> {
        denied()
    }

    fn local_address(&self) -> Result<network::IpSocketAddress, ErrorCode> {
        denied()
    }

    fn remote_address(&self) -> Result<network::IpSocketAddress, ErrorCode> {
        denied()
    }

    fn unicast_hop_limit(&self) -> Result<u8, ErrorCode> {
        denied()
    }

    fn set_unicast_hop_limit(&self, _value: u8) -> Result<(), ErrorCode> {
        denied()
    }

    fn receive_buffer_size(&self) -> Result<u64, ErrorCode> {
        denied()
    }

    fn set_receive_buffer_size(&self, _value: u64) -> Result<(), ErrorCode> {
        denied()
    }

    fn send_buffer_size(&self) -> Result<u64, ErrorCode> {
        denied()
    }

    fn set_send_buffer_size(&self, _value: u64) -> Result<(), ErrorCode> {
        denied()
    }

    fn subscribe(&self) -> Pollable {
        unreachable_subscribe("udp-socket")
    }
}

impl udp::GuestIncomingDatagramStream for IncomingDatagramStream {
    fn receive(&self, _max_results: u64) -> Result<Vec<udp::IncomingDatagram>, ErrorCode> {
        denied()
    }

    fn subscribe(&self) -> Pollable {
        unreachable_subscribe("incoming-datagram-stream")
    }
}

impl udp::GuestOutgoingDatagramStream for OutgoingDatagramStream {
    fn check_send(&self) -> Result<u64, ErrorCode> {
        denied()
    }

    fn send(&self, _datagrams: Vec<udp::OutgoingDatagram>) -> Result<u64, ErrorCode> {
        denied()
    }

    fn subscribe(&self) -> Pollable {
        unreachable_subscribe("outgoing-datagram-stream")
    }
}

impl udp::Guest for Component {
    type UdpSocket = UdpSocket;
    type IncomingDatagramStream = IncomingDatagramStream;
    type OutgoingDatagramStream = OutgoingDatagramStream;
}

impl udp_create_socket::Guest for Component {
    fn create_udp_socket(
        _address_family: network::IpAddressFamily,
    ) -> Result<udp::UdpSocket, ErrorCode> {
        denied()
    }
}
